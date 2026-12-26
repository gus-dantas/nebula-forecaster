"""The bot's pipeline with `claude -p` runs as the forecasters.

What changes against `NebulaForecaster`, which it extends and does not edit:
  - no research step: each run does its own research with web search and page fetch;
  - independent runs of the same model instead of 3 to 5 different models;
  - the answer is read from its last lines by exact pattern first (costs nothing); only when
    that fails the bot's usual parse path runs (parser model, then pattern, then rescue);
  - binary: the median of the runs; multiple choice and numeric: the bot's usual mix;
  - numbers: each run's six percentiles become a smooth curve (see `smooth_curve.py`), and a
    number with only a few possible values gets a probability per value (`value_answers.py`),
    where a loose answer counts only if the parser model gives every value its exact name;
  - when Claude answers with a usage limit, the questions left go to the `micro` profile.
Two ways in (see `main.py`): `BotConfig.agent_backend = "claude-cli"` with a dry run on given
posts, which posts nothing; and the live agent, a tournament rule with `profile = "agent"` on
the one machine that may use the subscription (`forecast_live`), where every question the
agent did not post goes to the `micro` profile in the same run.
"""

from __future__ import annotations

import contextvars
import json
import logging
import re
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from forecasting_tools import (
    BinaryQuestion,
    DateQuestion,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    Percentile,
    PredictedOptionList,
    ReasonedPrediction,
    structure_output,
)

from nebula_forecaster import agent_backend
from nebula_forecaster.agent_backend import ClaudeCliLlm
from nebula_forecaster.aggregation import (
    RawOption,
    RawOptionList,
    canonicalize_option_list,
    clamp_percentiles_to_question,
)
from nebula_forecaster.bot import NebulaForecaster, QuestionSkipped
from nebula_forecaster.config import AGENT_MODEL, AGENT_RUN_TIMEOUT_SECONDS, BotConfig, ModelSlot
from nebula_forecaster.ownership import may_start, minutes_to_close
from nebula_forecaster.prompts import (
    build_binary_prompt,
    build_date_prompt,
    build_multiple_choice_prompt,
    build_numeric_prompt,
    build_value_prompt,
)
from nebula_forecaster.smooth_curve import ready_mix, smooth_distribution
from nebula_forecaster.value_answers import outcome_names, parsed_shares, value_distribution

logger = logging.getLogger(__name__)

PROFILE = "agent"
FALLBACK_PROFILE = "agent-fallback-micro"
# Set while the bot's own parse path reads an answer that a run already gave.
_KEPT_ANSWER: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "agent_kept_answer", default=None
)


class _KeptAnswer:
    """Stands where a model is expected and gives back the answer a run already gave."""

    def __init__(self, text: str) -> None:
        self._text = text

    async def invoke(self, prompt: str) -> str:
        return self._text


NO_BRIEF = (
    "No research brief was prepared. Before answering, make several tool calls in sequence: "
    "search the web, open the resolution source page, search for consensus forecasts or leading "
    "indicators, and look up a historical series for the base rate. Do not answer after only one search."
)
# What the published comment says in the place of a research report: the note, then how the
# forecast was made from the runs that gave an answer.
LIVE_NOTE = (
    "No shared research report: each run below did its own web research (searches and page "
    "fetches) before answering."
)
SEVERAL_RUNS_NOTE = (
    "The forecast combines the independent runs: their median for a yes/no question, a weighted "
    "mix of them for the other types."
)
ONE_RUN_NOTE = "One run gave an answer, and the forecast follows it."
# A question this close to its end goes straight to the reserve: if an agent run failed
# there, no time would be left for anyone else.
LIVE_MIN_MINUTES_TO_CLOSE = 30.0
# The usage page is read again after this many questions, so that a long batch cannot go far
# past the stop line between two readings (the runs do not report the week of their own model).
LIVE_QUESTIONS_PER_READING = 5
NUMERIC_PERCENTILES = (10, 20, 40, 60, 80, 90)
_BINARY_LINE = re.compile(
    r"^[\s*_`>#-]*Probability\s*:\s*[*_`]*\s*(\d{1,3}(?:\.\d+)?)\s*%[\s*_`.]*$", re.I
)
_NUMERIC_STRICT = re.compile(
    r"^[\s*_`>-]*Percentile\s+(\d{1,2})\s*:\s*[*_`]*\s*"
    r"([-+\u2212]?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?)[\s*_`]*$",
    re.I,
)


def _tail_lines(text: str, count: int) -> list[str]:
    return [line for line in text.strip().splitlines() if line.strip()][-count:]


def strict_binary(text: str) -> float | None:
    """The probability of the final `Probability: NN%` line, when it is among the last lines."""
    for line in reversed(_tail_lines(text, 3)):
        match = _BINARY_LINE.match(line)
        if match:
            value = float(match.group(1)) / 100.0
            return value if 0.0 <= value <= 1.0 else None
    return None


def strict_options(
    text: str, options: list[str], slack: float = 0.03
) -> list[tuple[str, float]] | None:
    """Every option with its share, from the last lines; None unless all are there and sum to 100%."""
    lines = _tail_lines(text, len(options) + 3)
    found: dict[str, float] = {}
    for option in options:
        pattern = re.compile(
            rf"^[\s*_`>-]*{re.escape(option)}[\s*_`\"']*:\s*[*_`]*\s*(\d{{1,3}}(?:\.\d+)?)\s*%[\s*_`.]*$",
            re.I,
        )
        hits = [m for line in lines if (m := pattern.match(line))]
        if len(hits) != 1:
            return None
        found[option] = float(hits[0].group(1)) / 100.0
    if not 1 - slack <= sum(found.values()) <= 1 + slack:
        return None
    return [(option, found[option]) for option in options]


def strict_percentiles(text: str) -> list[tuple[int, float]] | None:
    """The six `Percentile N: value` lines at the end; None unless all six are there and rising."""
    found: dict[int, float] = {}
    for line in _tail_lines(text, len(NUMERIC_PERCENTILES) + 2):
        match = _NUMERIC_STRICT.match(line)
        if match:
            number = match.group(2).replace("\u2212", "-").replace(",", "")
            found[int(match.group(1))] = float(number)
    if tuple(sorted(found)) != NUMERIC_PERCENTILES:
        return None
    values = [found[p] for p in NUMERIC_PERCENTILES]
    if any(b <= a for a, b in zip(values, values[1:])):
        return None
    return [(p, found[p]) for p in NUMERIC_PERCENTILES]


def agent_config(
    base: BotConfig,
    captures: Path | str,
    runs: int = 3,
    model: str = AGENT_MODEL,
    effort: str = "high",
    parallel_questions: int = 2,
) -> BotConfig:
    """`base` with `runs` independent `claude -p` members and no paid last-resort forecaster."""
    slots = tuple(
        ModelSlot(
            name=f"agent_{i + 1}",
            family="claude-cli",
            model=f"claude-cli/{model}",
            reasoning_effort=effort,
            weight=1.0,
            timeout=AGENT_RUN_TIMEOUT_SECONDS,
            max_tokens=8000,
        )
        for i in range(runs)
    )
    return replace(
        base,
        profile=PROFILE,  # type: ignore[arg-type]
        ensemble=slots,
        fallback_forecaster_models=(),
        captures_path=str(captures),
        max_concurrent_questions=parallel_questions,
    )


class AgentForecaster(NebulaForecaster):
    """Publishes only when built with `live=True`; without it, it is a shadow."""

    def __init__(self, config: BotConfig, llm_factory=None, live: bool = False, **kwargs: Any) -> None:
        kwargs.setdefault("publish_reports_to_metaculus", live)
        kwargs.setdefault("skip_previously_forecasted_questions", live)
        if kwargs["publish_reports_to_metaculus"] and not live:
            raise ValueError("AgentForecaster is a shadow unless it is built with live=True.")
        super().__init__(config, **kwargs)
        self.live = live
        self._all_runs = config.ensemble
        self._own_fallbacks = self._fallback_slots
        make = llm_factory or (
            lambda slot: ClaudeCliLlm(
                slot.name,
                model=slot.model.split("/", 1)[-1],
                effort=slot.reasoning_effort or "high",
                timeout=slot.timeout,
            )
        )
        self._slot_llms = {slot.name: make(slot) for slot in config.ensemble}  # type: ignore[assignment]
        # How each run's answer was read: by exact pattern, by the bot's parse path, or not at all.
        self.answers_read: dict[str, int] = {"pattern": 0, "parser": 0, "unreadable": 0}
        self.question_seconds: dict[int, float] = {}

    def use_runs(self, count: int | None) -> None:
        """From the next question on `count` runs each; None for all of them.

        The runs left out stand in one at a time, only when none of the first gave a forecast.
        """
        first = self._all_runs if count is None else self._all_runs[: max(1, count)]
        self.bot_config = replace(self.bot_config, ensemble=first)
        self._fallback_slots = (*self._all_runs[len(first) :], *self._own_fallbacks)

    async def _run_individual_question(self, question: MetaculusQuestion) -> Any:
        started = time.monotonic()
        try:
            return await super()._run_individual_question(question)
        finally:
            self.question_seconds[self._qid(question)] = round(time.monotonic() - started, 1)

    async def run_research(self, question: MetaculusQuestion) -> str:
        async with self._question_semaphore:
            secs_left = self._seconds_until_close(question)
            if secs_left is not None and secs_left < self.bot_config.min_seconds_before_close:
                reason = f"only {secs_left:.0f}s left before the forecast stops counting (spot score or close)"
                self._note_skip(question, reason)
                raise QuestionSkipped(f"Skipping question {question.id_of_post}: {reason}.")
            await self._assert_above_floor(question)
            return NO_BRIEF

    async def _research_and_make_predictions(self, question: MetaculusQuestion) -> Any:
        result = await super()._research_and_make_predictions(question)
        if self.live:
            # NO_BRIEF is an instruction to the model; readers of the comment get the note.
            how = SEVERAL_RUNS_NOTE if len(result.predictions) > 1 else ONE_RUN_NOTE
            result.research_report = f"{LIVE_NOTE} {how}"
        return result

    def _active_forecaster_llm(self) -> tuple[str, Any]:
        name, llm = super()._active_forecaster_llm()
        kept = _KEPT_ANSWER.get()
        return (name, _KeptAnswer(kept)) if kept is not None else (name, llm)

    async def _usual_parse(self, reasoning: str, parse: Callable[[], Any]) -> Any:
        """The bot's own parse path on an answer the pattern did not read.

        The bot's path asks its model again; here it gets `reasoning` back instead, so no
        second run is made. (The prompt holds the time to the minute, so matching the
        prompt text is not enough: a run takes about a minute.)
        """
        token = _KEPT_ANSWER.set(reasoning)
        try:
            parsed = await parse()
        except Exception:
            self.answers_read["unreadable"] += 1
            raise
        finally:
            _KEPT_ANSWER.reset(token)
        self.answers_read["parser"] += 1
        return parsed

    async def _run_forecast_on_binary(
        self, question: BinaryQuestion, research: str
    ) -> ReasonedPrediction[float]:
        _, llm = self._active_forecaster_llm()
        reasoning = await llm.invoke(build_binary_prompt(question, research))
        value = strict_binary(reasoning)
        if value is None:
            return await self._usual_parse(
                reasoning, lambda: NebulaForecaster._run_forecast_on_binary(self, question, research)
            )
        self.answers_read["pattern"] += 1
        value = max(self.bot_config.binary_clip_min, min(self.bot_config.binary_clip_max, value))
        return ReasonedPrediction(prediction_value=value, reasoning=reasoning)

    async def _run_forecast_on_multiple_choice(
        self, question: MultipleChoiceQuestion, research: str
    ) -> ReasonedPrediction[PredictedOptionList]:
        _, llm = self._active_forecaster_llm()
        reasoning = await llm.invoke(build_multiple_choice_prompt(question, research))
        pairs = strict_options(reasoning, list(question.options))
        if pairs is None:
            return await self._usual_parse(
                reasoning,
                lambda: NebulaForecaster._run_forecast_on_multiple_choice(self, question, research),
            )
        self.answers_read["pattern"] += 1
        raw = RawOptionList(
            predicted_options=[RawOption(option_name=o, probability=p) for o, p in pairs]
        )
        parsed = canonicalize_option_list(
            raw, question.options, prob_floor=self.bot_config.mc_prob_floor
        )
        return ReasonedPrediction(prediction_value=parsed, reasoning=reasoning)

    async def _run_forecast_on_numeric(
        self, question: NumericQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        outcomes = outcome_names(question)
        if outcomes:
            return await self._forecast_every_value(question, research, outcomes)
        _, llm = self._active_forecaster_llm()
        lower_msg, upper_msg = self._bound_messages(question)
        reasoning = await llm.invoke(build_numeric_prompt(question, research, lower_msg, upper_msg))
        pairs = strict_percentiles(reasoning)
        if pairs is None:
            parsed = await self._usual_parse(
                reasoning, lambda: NebulaForecaster._run_forecast_on_numeric(self, question, research)
            )
            percentiles = parsed.prediction_value.declared_percentiles
        else:
            self.answers_read["pattern"] += 1
            percentiles = [Percentile(percentile=p / 100.0, value=v) for p, v in pairs]
            percentiles = clamp_percentiles_to_question(percentiles, question)
        dist = smooth_distribution(percentiles, question)
        return ReasonedPrediction(prediction_value=dist, reasoning=reasoning)

    async def _forecast_every_value(
        self, question: NumericQuestion, research: str, outcomes: list[str]
    ) -> ReasonedPrediction[NumericDistribution]:
        """A number with only a few possible values: the run gives each of them a probability."""
        _, llm = self._active_forecaster_llm()
        bounds = self._bound_messages(question)
        reasoning = await llm.invoke(build_value_prompt(question, research, *bounds, outcomes))
        text = reasoning.replace("\u2212", "-")  # the typographic minus of "Value -1"
        # A long list seldom adds up to exactly 100; every name is matched, so a wider sum is safe.
        pairs = strict_options(text, outcomes, slack=0.1)
        if pairs is None:
            shares = await self._usual_parse(text, lambda: self._parse_every_value(text, outcomes))
        else:
            self.answers_read["pattern"] += 1
            shares = dict(pairs)
        dist = value_distribution(shares, question)
        return ReasonedPrediction(prediction_value=dist, reasoning=reasoning)

    async def _parse_every_value(self, text: str, outcomes: list[str]) -> dict[str, float]:
        """The parser model copies the list out of a loose answer. Not the bot's path for options:
        that one matches names by likeness, and here a wrong match puts the share on a wrong value."""
        raw = await structure_output(
            text_to_structure=text,
            output_type=RawOptionList,
            model=self._parser_llm,
            num_validation_samples=1,
            additional_instructions=(
                f"Every option_name MUST be one of these exact strings, each of them once: {outcomes}. "
                'A bare number in the text stands for "Value" and that number. '
                "Include every outcome even if its probability is 0%."
            ),
        )
        return parsed_shares(raw, outcomes, text)

    async def _run_forecast_on_date(self, question: DateQuestion, research: str) -> Any:
        _, llm = self._active_forecaster_llm()
        lower_msg, upper_msg = self._bound_messages(question)
        # Dates have no exact pattern here: the bot's own date parse reads the one answer.
        reasoning = await llm.invoke(build_date_prompt(question, research, lower_msg, upper_msg))
        return await self._usual_parse(
            reasoning, lambda: NebulaForecaster._run_forecast_on_date(self, question, research)
        )

    async def _aggregate_core(self, predictions: list, question: MetaculusQuestion) -> Any:
        if isinstance(question, BinaryQuestion):
            middle = statistics.median(float(p) for p in predictions)
            return max(
                self.bot_config.binary_clip_min, min(self.bot_config.binary_clip_max, middle)
            )
        mix = await super()._aggregate_core(predictions, question)
        # A date question is not a NumericQuestion: it keeps the library's path.
        return ready_mix(mix) if isinstance(question, NumericQuestion) else mix


# ---------------------------------------------------------------- run with the micro fallback


def read_rows(path: Path | str) -> list[dict]:
    rows: list[dict] = []
    try:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    continue
    except OSError:
        pass
    return rows


def done_question_ids(rows: list[dict]) -> set[int]:
    """Questions that have an agent row: a forecast, or a recorded hand-over to `micro`."""
    return {
        int(r["question_id"])
        for r in rows
        if r.get("question_id") is not None and str(r.get("profile", "")).startswith(PROFILE)
    }


def fallback_row(question: Any, reason: str) -> dict:
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "post_id": question.id_of_post,
        "question_id": question.id_of_question,
        "question_type": type(question).__name__,
        "profile": PROFILE,
        "published": False,
        "fallback": "micro",
        "not_posted_reason": reason,
        "succeeded_members": [],
        "aggregate": None,
        "cost_usd": 0.0,
    }


async def forecast_with_fallback(
    questions: Sequence[Any],
    bot: Any,
    fallback_bot_factory: Callable[[], Any],
    mode: str,
    captures: Path | str,
    backend: Any = ClaudeCliLlm,
) -> dict:
    """Forecast with the agent bot and hand the rest to `micro` on a usage limit.

    `mode` "run": the `micro` bot of `fallback_bot_factory` forecasts what the agent could not
    (paid, a few cents). "record": only a row with "fallback": "micro" is written, for a
    shadow whose `micro` forecast exists elsewhere. A question stopped by one of our own
    guards gets no row and is left for the next run. Returns the summary.
    """
    before = len(read_rows(captures))
    started = time.monotonic()
    reports = await bot.forecast_questions(questions, return_exceptions=True) if questions else []
    wall = time.monotonic() - started
    agent_rows = read_rows(captures)[before:]
    got = done_question_ids(agent_rows)
    missing = [q for q in questions if int(q.id_of_question) not in got]
    reason = backend.limit_reason
    fallbacks = 0
    retry_later = 0
    if missing and reason:
        if not backend.real_limit:
            retry_later = len(missing)
        elif mode == "run":
            micro = fallback_bot_factory()
            await micro.forecast_questions(missing, return_exceptions=True)
            fallbacks = len(done_question_ids(read_rows(captures)[before:]) - got)
        else:
            with open(captures, "a", encoding="utf-8") as handle:
                for question in missing:
                    handle.write(json.dumps(fallback_row(question, reason)) + "\n")
            fallbacks = len(missing)
    new_rows = read_rows(captures)[before:]
    # `question_seconds` counts from the start of the batch, so it holds the wait in line
    # for a free run; the pace of the batch is the wall time over the questions done.
    seconds = [float(s) for s in getattr(bot, "question_seconds", {}).values()]
    return {
        "questions": len(questions),
        "forecast": len(got),
        "fallback": fallbacks,
        "retry_later": retry_later,
        "failed": len(missing) - fallbacks - retry_later,
        "types": sorted({str(r.get("question_type")) for r in agent_rows}),
        "answers_read": dict(getattr(bot, "answers_read", {})),
        "runs_failed": sum(int(r.get("error_count") or 0) for r in agent_rows),
        "seconds_per_question_mean": round(sum(seconds) / len(seconds), 1) if seconds else None,
        "seconds_per_question_max": max(seconds) if seconds else None,
        "wall_seconds": round(wall, 1),
        "seconds_per_question_wall": round(wall / len(got), 1) if got else None,
        "openrouter_usd": round(sum(float(r.get("cost_usd") or 0.0) for r in new_rows), 4),
        "limit": reason,
        "real_limit": bool(backend.real_limit),
        "errors": [str(r)[:200] for r in reports if isinstance(r, BaseException)][:5],
    }


# ---------------------------------------------------------------- live, with micro as the reserve


async def _live_block_reason(meter: Callable[[], Any]) -> str | None:
    """Why the agent may not start this batch, or None. Needs a good usage page of this moment."""
    try:
        reading = await meter()
        if reading.get("error"):
            logger.warning("Agent usage page: %s. Reading it once more.", reading["error"])
            reading = await meter()
        logger.info("Agent usage page: %s", reading.get("utilization") or reading.get("error"))
        if reading.get("error"):
            return f"usage page: {reading['error']}, so the share guard is blind"
        return agent_backend.blocked_reason(agent_backend.read_usage(), datetime.now(UTC))
    except Exception as exc:
        logger.exception("The usage guard of the agent failed.")
        return f"the usage guard failed: {type(exc).__name__}: {exc}"[:300]


async def forecast_live(
    questions: Sequence[Any],
    bot: Any,
    reserve: Any,
    backend: Any = ClaudeCliLlm,
    meter: Callable[[], Any] = agent_backend.read_meter,
) -> list:
    """Forecast and publish with the agent; what it did not publish goes to `reserve`.

    Returns the reports and errors of the run. A question the agent failed on counts by what
    the reserve did with it. Both bots check the time slice of this machine and the live
    forecast on Metaculus before they start and before they publish, so a question the cloud
    took meanwhile is not forecast again. What the agent did publish is known from its own
    client, also when the live check cannot be read, and never goes to the reserve.
    No error of the agent leaves this function: the reserve must always get its turn.
    """
    runner = bot.bot_config.runner
    fresh = [
        q
        for q in questions
        if not getattr(q, "already_forecasted", False)
        and may_start(runner, *bot._window_args(q))
    ]
    if not fresh:
        return []
    late = []
    for question in fresh:
        left = minutes_to_close(question)
        if left is not None and left < LIVE_MIN_MINUTES_TO_CLOSE:
            late.append(question)
    batch = [q for q in fresh if not any(q is other for other in late)]
    posted: list = []
    for start in range(0, len(batch), LIVE_QUESTIONS_PER_READING):
        reason = backend.limit_reason or await _live_block_reason(meter)
        if reason:
            logger.warning("Agent not started: %s. The %s profile takes over.", reason, reserve.bot_config.profile)
            break
        try:
            light = agent_backend.light_reason(agent_backend.read_usage(), datetime.now(UTC))
            if light:
                logger.warning("The agent makes one run a question: %s.", light)
            bot.use_runs(1 if light else None)
            results = await bot.forecast_questions(
                batch[start : start + LIVE_QUESTIONS_PER_READING], return_exceptions=True
            )
        except Exception as exc:
            logger.exception("The agent stopped with an error.")
            results = [exc]
        posted += [r for r in results if not isinstance(r, BaseException)]
        for error in results:
            if isinstance(error, BaseException):
                logger.warning("Agent did not publish a forecast: %s", str(error)[:300])
    done = {int(r.question.id_of_question) for r in posted}
    left_over = [q for q in fresh if int(q.id_of_question) not in done and not bot.published_here(q)]
    unclear = [q for q in left_over if bot.fate_unclear(q)]
    if unclear:
        # Sent, no answer, and the site could not be read. The cloud looks again in its own time.
        logger.error("Not known if these posts got a forecast, no reserve: %s", [q.id_of_post for q in unclear])
        left_over = [q for q in left_over if not bot.fate_unclear(q)]
    if not left_over:
        return posted
    logger.warning(
        "Reserve (%s profile) takes %d question(s): %s",
        reserve.bot_config.profile,
        len(left_over),
        [q.id_of_post for q in left_over],
    )
    return posted + list(await reserve.forecast_questions(left_over, return_exceptions=True))
