"""NebulaForecaster: decorrelated multi-lab ensemble subclass of Metaculus ForecastBot."""

from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from forecasting_tools import (
    BinaryPrediction,
    BinaryQuestion,
    ConditionalPrediction,
    ConditionalQuestion,
    DatePercentile,
    DateQuestion,
    ForecastBot,
    GeneralLlm,
    MetaculusQuestion,
    MonetaryCostManager,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    Percentile,
    PredictedOptionList,
    PredictionTypes,
    ReasonedPrediction,
    clean_indents,
    structure_output,
)
from forecasting_tools.data_models.forecast_report import ResearchWithPredictions

from nebula_forecaster.aggregation import (
    RawOptionList,
    aggregate_binary,
    aggregate_multiple_choice,
    aggregate_numeric_cdfs,
    canonicalize_option_list,
    clamp_percentiles_to_question,
    fallback_parse_binary,
    fallback_parse_date_percentiles,
    fallback_parse_multiple_choice,
    fallback_parse_numeric_percentiles,
    raw_option_sum,
)
from nebula_forecaster.config import BotConfig, ModelSlot, check_openrouter_balance, money
from nebula_forecaster.ownership import (
    is_market_pulse,
    may_post,
    may_start,
    minutes_since_open,
    minutes_to_close,
)
from nebula_forecaster.prompts import (
    build_binary_prompt,
    build_date_prompt,
    build_multiple_choice_prompt,
    build_numeric_prompt,
)
from nebula_forecaster.publishing import RecordingClient
from nebula_forecaster.research import run_research_pipeline

logger = logging.getLogger(__name__)

# Waits before each new try of a comment that failed while its forecast went through.
COMMENT_RETRY_SECONDS = (5.0, 20.0, 60.0)

_ACTIVE_SLOT: contextvars.ContextVar[ModelSlot | None] = contextvars.ContextVar(
    "nebula_active_slot", default=None
)


class QuestionSkipped(RuntimeError):
    """The bot chose not to forecast this question now. A skip is not a failure."""


class BalanceFloorReached(QuestionSkipped):
    """Starting this question could take the shared key under the money floor."""


def find_skip(exc: BaseException | None) -> QuestionSkipped | None:
    """Find a QuestionSkipped inside the wrappers forecasting-tools puts around errors."""
    seen: set[int] = set()
    stack: list[BaseException | None] = [exc]
    while stack:
        item = stack.pop()
        if item is None or id(item) in seen:
            continue
        seen.add(id(item))
        if isinstance(item, QuestionSkipped):
            return item
        stack.extend(getattr(item, "exceptions", ()) or ())
        stack.append(item.__cause__)
        stack.append(item.__context__)
    return None


# A usable distribution needs several percentiles; one or two means the parser
# grabbed a stray number from a truncated answer.
MIN_PARSED_PERCENTILES = 3


FORMAT_SPEC_BINARY = "Probability: ZZ%"
FORMAT_SPEC_NUMERIC = "\n".join(f"Percentile {p}: XX" for p in (10, 20, 40, 60, 80, 90))
FORMAT_SPEC_DATE = "\n".join(f"Percentile {p}: YYYY-MM-DD" for p in (10, 20, 40, 60, 80, 90))


def summarize_prediction(value: Any) -> Any:
    """Compact JSON-safe summary of a member or aggregate forecast for calibration logs."""
    try:
        if isinstance(value, (int, float)):
            return round(float(value), 4)
        if isinstance(value, PredictedOptionList):
            return {o.option_name: round(float(o.probability), 4) for o in value.predicted_options}
        if isinstance(value, NumericDistribution):
            cdf = value.get_cdf()
            out: dict[str, float] = {}
            for label, q in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9)):
                hit = next((pt.value for pt in cdf if pt.percentile >= q), cdf[-1].value)
                out[label] = round(float(hit), 4)
            return out
    except Exception as exc:  # logging must never break a forecast
        return f"unsummarizable: {type(exc).__name__}"
    return str(value)[:200]


def _current_question_cost() -> float | None:
    """Cost so far of the innermost MonetaryCostManager (ForecastBot opens one per question)."""
    managers = MonetaryCostManager._active_limit_managers.get()
    if not managers:
        return None
    return round(float(managers[-1].current_usage), 5)


def _require_answer_text(reasoning: str | None, slot_name: str) -> None:
    """Fail fast (and skip the paid parser call) when a model returned no answer text."""
    if not reasoning or not reasoning.strip():
        raise ValueError(f"{slot_name} returned an empty answer (likely token cap hit during reasoning).")


def _make_general_llm(
    model: str,
    reasoning_effort: str | None = None,
    timeout: int = 240,
    max_tokens: int = 8000,
    allowed_tries: int = 2,
) -> GeneralLlm:
    kwargs: dict[str, Any] = {
        "model": model,
        "temperature": None,
        "timeout": timeout,
        "max_tokens": max_tokens,
        "allowed_tries": allowed_tries,
    }
    if reasoning_effort:
        kwargs["reasoning"] = {"effort": reasoning_effort}
    return GeneralLlm(**kwargs)


class NebulaForecaster(ForecastBot):
    """Decorrelated multi-family AI forecasting bot for Metaculus FutureEval."""

    def __init__(
        self,
        config: BotConfig,
        publish_reports_to_metaculus: bool = True,
        skip_previously_forecasted_questions: bool = True,
        **kwargs: Any,
    ) -> None:
        self.bot_config = config
        self._fallback_slots: tuple[ModelSlot, ...] = tuple(
            ModelSlot(
                name=f"fallback_{i}",
                family="fallback",
                model=model,
                reasoning_effort="low",
                weight=1.0,
                timeout=180,
                max_tokens=6000,
            )
            for i, model in enumerate(config.fallback_forecaster_models)
        )
        self._slot_llms: dict[str, GeneralLlm] = {
            slot.name: _make_general_llm(
                model=slot.model,
                reasoning_effort=slot.reasoning_effort,
                timeout=slot.timeout,
                max_tokens=slot.max_tokens,
                allowed_tries=2,
            )
            for slot in (*config.ensemble, *self._fallback_slots)
        }
        self._researcher_llm = _make_general_llm(
            model=config.researcher_model,
            reasoning_effort=config.researcher_reasoning_effort,
            timeout=150,
            max_tokens=config.researcher_max_tokens,
            allowed_tries=2,
        )
        # The fallback is an :online chat model in every profile, so it keeps "low".
        self._researcher_fallback_llm = _make_general_llm(
            model=config.researcher_fallback_model,
            reasoning_effort="low",
            timeout=150,
            max_tokens=config.researcher_max_tokens,
            allowed_tries=1,
        )
        self._second_researcher_llm: GeneralLlm | None = (
            _make_general_llm(
                model=config.second_researcher_model,
                reasoning_effort=None,
                timeout=150,
                max_tokens=2500,
                allowed_tries=1,
            )
            if config.second_researcher_model
            else None
        )
        self._reformat_llm = _make_general_llm(
            model=config.reformat_model,
            reasoning_effort=None,
            timeout=90,
            max_tokens=600,
            allowed_tries=2,
        )
        self._parser_llm = _make_general_llm(
            model=config.parser_model,
            reasoning_effort=None,
            timeout=90,
            max_tokens=2000,
            allowed_tries=2,
        )
        self._question_semaphore = asyncio.Semaphore(config.max_concurrent_questions)
        self._balance_lock = asyncio.Lock()
        # "Never read" must be -inf, not 0: time.monotonic() counts from boot, so on a
        # machine that started under a minute ago 0 would look like a fresh reading of
        # None and the floor check would be skipped.
        self._balance_cache: tuple[float, float | None] = (float("-inf"), None)
        self._last_member_weights: dict[int, list[float]] = {}
        self._capture_context: dict[int, dict[str, Any]] = {}
        # question -> (aggregate, cost, why it may not be posted), until its row is written.
        self._outcome: dict[int, tuple[Any, float | None, str | None]] = {}
        # Questions being paid for right now: their cost is not in the balance reading yet.
        self._inflight: set[int] = set()
        self._floor_lock = asyncio.Lock()
        # (minutes since open, minutes to close) when this run took each question.
        self._started_at: dict[int, tuple[float | None, float | None]] = {}
        # question id -> the question whose forecast is being sent now (see publishing.py).
        self._sending: dict[int, MetaculusQuestion] = {}
        # (post id, reason) for every question this run decided not to forecast.
        self.skipped: list[tuple[int | None, str]] = []
        # --claims-only: list what this runner would forecast now, without forecasting.
        self.claims_only: bool = False
        self.claimed: list[int | None] = []

        if kwargs.get("metaculus_client") is None:
            kwargs["metaculus_client"] = RecordingClient()
        super().__init__(
            research_reports_per_question=1,
            predictions_per_research_report=len(config.ensemble),
            use_research_summary_to_forecast=False,
            publish_reports_to_metaculus=publish_reports_to_metaculus,
            skip_previously_forecasted_questions=skip_previously_forecasted_questions,
            extra_metadata_in_explanation=False,
            # One good member is enough to post. A forecast always beats a missed question.
            required_successful_predictions=0.0,
            llms={
                "default": next(iter(self._slot_llms.values())),
                "parser": self._parser_llm,
                "researcher": self._researcher_llm,
                "summarizer": self._parser_llm,
            },
            **kwargs,
        )
        if isinstance(self.metaculus_client, RecordingClient):
            self.metaculus_client.before_send = self._check_before_send
            self.metaculus_client.is_there = self._is_on_the_site

    def _seconds_until_close(self, question: MetaculusQuestion) -> float | None:
        """Seconds left before the forecast stops counting (spot scoring time or close)."""
        left = minutes_to_close(question)
        return None if left is None else left * 60.0

    def _active_forecaster_llm(self) -> tuple[str, GeneralLlm]:
        slot = _ACTIVE_SLOT.get()
        if slot is not None and slot.name in self._slot_llms:
            return slot.name, self._slot_llms[slot.name]
        first = self.bot_config.ensemble[0]
        return first.name, self._slot_llms[first.name]

    # ---- who forecasts what: local machine or cloud workflow (see ownership.py) ----

    def _guards_active(self) -> bool:
        """Live double-forecast checks run for real posts and for any named runner."""
        return self.bot_config.runner != "any" or (
            bool(self.publish_reports_to_metaculus) and bool(self.skip_previously_forecasted_questions)
        )

    def _window_args(self, question: MetaculusQuestion) -> tuple[float | None, float | None, bool]:
        return minutes_since_open(question), minutes_to_close(question), is_market_pulse(question)

    def _fetch_live_question(self, post_id: int, question_id: int | None = None) -> MetaculusQuestion | None:
        """Fresh copy of the question from Metaculus (blocking call; run it in a thread).

        A group post (every Market Pulse question) holds several questions: the one with
        `question_id` is returned, or None when it is not there.
        """
        from forecasting_tools import MetaculusClient

        fresh = MetaculusClient().get_question_by_post_id(post_id, group_question_mode="unpack_subquestions")
        if isinstance(fresh, list):
            fresh = next((q for q in fresh if question_id is not None and q.id_of_question == question_id), None)
        return fresh if isinstance(fresh, MetaculusQuestion) else None

    def published_here(self, question: MetaculusQuestion) -> bool:
        """True when Metaculus accepted a forecast of this very bot object on the question."""
        sent = getattr(self.metaculus_client, "forecast_ids", ())
        return question.id_of_question is not None and int(question.id_of_question) in sent

    def fate_unclear(self, question: MetaculusQuestion) -> bool:
        """True when a forecast of this bot was sent and nobody could say if it arrived."""
        unclear = getattr(self.metaculus_client, "unclear_ids", ())
        return question.id_of_question is not None and int(question.id_of_question) in unclear

    def _check_before_send(self, question_id: int) -> None:
        """Called right before a forecast leaves, after every wait of the library.

        A computer that slept in one of those waits must not post over the other runner.
        """
        question = self._sending.get(question_id)
        if question is not None and self._guards_active():
            self._assert_in_post_window(question)

    def _is_on_the_site(self, question_id: int) -> bool | None:
        """Did a forecast that got no clear answer arrive? None when nobody can say."""
        question = self._sending.get(question_id)
        if question is None or not question.id_of_post:
            return None
        self._check_before_send(question_id)  # past our window it could be the other runner's
        fresh = self._fetch_live_question(int(question.id_of_post), question_id)
        return None if fresh is None else bool(fresh.already_forecasted)

    async def _forecast_already_posted(self, question: MetaculusQuestion) -> bool:
        """True when Metaculus now shows a forecast from this account on the question.

        The other runner may have posted after this run listed the question. When the
        check itself fails we go on: a missed question costs more than a rare repeat.
        """
        if self.published_here(question):
            return True
        post_id = question.id_of_post
        if not post_id:
            return False
        try:
            fresh = await asyncio.wait_for(
                asyncio.to_thread(self._fetch_live_question, int(post_id), question.id_of_question),
                timeout=45,
            )
        except Exception as exc:
            logger.warning("Live forecast check failed for post %s: %s", post_id, exc)
            return False
        return bool(fresh is not None and fresh.already_forecasted)

    def _note_skip(self, question: MetaculusQuestion, reason: str) -> None:
        self.skipped.append((question.id_of_post, reason))
        logger.info("Skip post %s: %s", question.id_of_post, reason)

    async def _claimable(self, questions: Sequence[MetaculusQuestion]) -> list[MetaculusQuestion]:
        """Drop questions that belong to the other runner now, or already have a forecast."""
        runner = self.bot_config.runner
        mine: list[MetaculusQuestion] = []
        for question in questions:
            if self.skip_previously_forecasted_questions and question.already_forecasted:
                mine.append(question)  # the base class drops it and logs the count
                continue
            age, to_close, market_pulse = self._window_args(question)
            if not may_start(runner, age, to_close, market_pulse):
                self._note_skip(
                    question,
                    f"outside the {runner} runner's window (open {age if age is None else round(age)} min, "
                    f"closes in {to_close if to_close is None else round(to_close)} min)",
                )
                continue
            self._started_at[self._qid(question)] = (age, to_close)
            mine.append(question)
        if not self._guards_active():
            return mine
        checks = await asyncio.gather(
            *(
                self._forecast_already_posted(q)
                if not (self.skip_previously_forecasted_questions and q.already_forecasted)
                else asyncio.sleep(0, result=False)
                for q in mine
            )
        )
        kept: list[MetaculusQuestion] = []
        for question, posted in zip(mine, checks):
            if posted:
                self._note_skip(question, "a forecast is already on Metaculus (live check before spending)")
            else:
                kept.append(question)
        return kept

    async def forecast_questions(  # type: ignore[override]
        self,
        questions: Sequence[MetaculusQuestion],
        return_exceptions: bool = False,
    ) -> Any:
        claim = await self._claimable(list(questions))
        if self.claims_only:
            # Diagnostic: say what this runner would take right now, then spend nothing.
            for question in claim:
                if self.skip_previously_forecasted_questions and question.already_forecasted:
                    self._note_skip(question, "already forecast (question list)")
                else:
                    self.claimed.append(question.id_of_post)
            return []
        return await super().forecast_questions(claim, return_exceptions=return_exceptions)

    async def _run_individual_question(self, question: MetaculusQuestion) -> Any:
        error: BaseException | None = None
        comment_posted: bool | None = None
        try:
            return await super()._run_individual_question(question)
        except BaseException as exc:
            error = exc
            raise
        finally:
            # The spend of this question shows up in the next balance reading, not the cached one.
            self._inflight.discard(self._qid(question))
            self._balance_cache = (float("-inf"), None)
            if question.id_of_question is not None:
                self._sending.pop(int(question.id_of_question), None)
            try:
                comment_posted = await self._settle_comment(question)
            finally:
                # Written after publishing, so `published` says what happened, not what was planned.
                self._record_capture(question, error, comment_posted)

    async def _settle_comment(self, question: MetaculusQuestion) -> bool | None:
        """Send again, alone, a comment that failed. True: posted; None: no forecast was published.

        The reasoning of every forecast must be on Metaculus, and the forecast itself must not
        be made twice for it. A comment that still fails is kept in a file next to the captures.
        """
        client = self.metaculus_client
        if not isinstance(client, RecordingClient) or not self.published_here(question):
            return None
        post_id = int(question.id_of_post or 0)
        text = client.take_unsent_comment(post_id)
        if text is None:
            return True
        for wait in COMMENT_RETRY_SECONDS:
            await asyncio.sleep(wait)
            try:
                await asyncio.to_thread(client.send_comment, post_id, text)
                return True
            except Exception as exc:
                logger.warning("Comment on post %s failed again: %s", post_id, str(exc)[:300])
        try:
            folder = Path(self.bot_config.captures_path).parent / "unsent-comments"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"{post_id}-{self._qid(question)}.md").write_text(text, encoding="utf-8")
        except OSError as exc:
            logger.warning("The comment on post %s could not be kept: %s", post_id, exc)
        logger.error("Post %s has a forecast without its comment.", post_id)
        return False

    async def _assert_may_post(self, question: MetaculusQuestion) -> None:
        """Last check before a forecast is published: still our window, still no forecast."""
        if not self._guards_active():
            return
        self._assert_in_post_window(question)
        if await self._forecast_already_posted(question):
            reason = "a forecast appeared on Metaculus while this run worked (live check before posting)"
            self._note_skip(question, reason)
            raise QuestionSkipped(f"Skipping post {question.id_of_post}: {reason}.")
        # The live check can take long (a slow site, a computer that went to sleep).
        self._assert_in_post_window(question)

    def _assert_in_post_window(self, question: MetaculusQuestion) -> None:
        runner = self.bot_config.runner
        age, to_close, market_pulse = self._window_args(question)
        started_age, started_to_close = self._started_at.get(self._qid(question), (None, None))
        if not may_post(
            runner,
            age,
            to_close,
            market_pulse,
            started_age_min=started_age,
            started_to_close_min=started_to_close,
        ):
            reason = f"finished after the {runner} runner's post deadline; leaving it to the other runner"
            self._note_skip(question, reason)
            raise QuestionSkipped(f"Skipping post {question.id_of_post}: {reason}.")

    async def run_research(self, question: MetaculusQuestion) -> str:
        async with self._question_semaphore:
            secs_left = self._seconds_until_close(question)
            if secs_left is not None and secs_left < self.bot_config.min_seconds_before_close:
                reason = f"only {secs_left:.0f}s left before the forecast stops counting (spot score or close)"
                self._note_skip(question, reason)
                raise QuestionSkipped(f"Skipping question {question.id_of_post}: {reason}.")
            await self._assert_above_floor(question)
            fast_path = (
                secs_left is not None
                and secs_left < self.bot_config.fast_path_seconds_before_close
            )
            try:
                return await run_research_pipeline(
                    question=question,
                    config=self.bot_config,
                    researcher_llm=self._researcher_llm,
                    fallback_researcher_llm=self._researcher_fallback_llm,
                    fast_path=fast_path,
                    second_researcher_llm=self._second_researcher_llm,
                )
            except Exception as exc:
                # Research must never cost us the question: forecast from the question text.
                logger.warning("Research pipeline failed for post %s: %s", question.id_of_post, exc)
                return (
                    "### Research unavailable\nThe research step failed for this run. Forecast "
                    "from base rates and the question text, keeping wide uncertainty."
                )

    async def _spendable_balance(self) -> float | None:
        """OpenRouter spendable balance, cached for 60 s so parallel questions share one call."""
        async with self._balance_lock:
            checked_at, value = self._balance_cache
            if time.monotonic() - checked_at < 60:
                return value
            try:
                bal = await check_openrouter_balance()
                rem = bal.get("effective_remaining")
                value = float(rem) if isinstance(rem, (int, float)) else None
            except Exception:
                value = None
            self._balance_cache = (time.monotonic(), value)
            return value

    async def _assert_above_floor(self, question: MetaculusQuestion) -> None:
        """Refuse to start a question that could push the shared key under the money floor."""
        floor = self.bot_config.min_balance_usd
        if floor <= 0:
            return
        reserve = self.bot_config.per_question_reserve_usd
        async with self._floor_lock:
            remaining = await self._spendable_balance()
            # Money already promised but not yet in the balance reading: questions this run
            # is working on, plus one reserve for the other runner on the same key.
            committed = reserve * len(self._inflight)
            if self.bot_config.runner != "any":
                committed += reserve
            if remaining is not None and remaining - committed < floor + reserve:
                reason = (
                    f"Balance floor: {money(remaining)} left minus ${committed:.2f} in flight is under "
                    f"${floor:.2f} + ${reserve:.2f} reserve"
                )
                self._note_skip(question, reason)
                raise BalanceFloorReached(f"{reason}; not starting post {question.id_of_post}.")
            self._inflight.add(self._qid(question))

    def _qid(self, question: MetaculusQuestion) -> int:
        return int(question.id_of_question or question.id_of_post or id(question))

    async def _run_slot_prediction(
        self, slot: ModelSlot, question: MetaculusQuestion, research: str
    ) -> tuple[ModelSlot, ReasonedPrediction[Any]]:
        token = _ACTIVE_SLOT.set(slot)
        try:
            pred = await self._make_prediction(question, research)
            tagged_reasoning = f"### Model: {slot.name} ({slot.model})\n{pred.reasoning}"
            return slot, ReasonedPrediction(
                prediction_value=pred.prediction_value,
                reasoning=tagged_reasoning,
            )
        finally:
            _ACTIVE_SLOT.reset(token)

    async def _research_and_make_predictions(
        self, question: MetaculusQuestion
    ) -> ResearchWithPredictions[PredictionTypes]:
        notepad = await self._get_notepad(question)
        notepad.total_research_reports_attempted += 1
        research = await self.run_research(question)

        valid_predictions: list[ReasonedPrediction[Any]] = []
        valid_weights: list[float] = []
        errors: list[str] = []
        member_summary: list[dict[str, Any]] = []

        async def run_slots(slots: Sequence[ModelSlot]) -> None:
            raw_results = await asyncio.gather(
                *(self._run_slot_prediction(slot, question, research) for slot in slots),
                return_exceptions=True,
            )
            for slot, res in zip(slots, raw_results):
                if isinstance(res, BaseException):
                    logger.warning(
                        "Ensemble slot %s failed on post %s: %s", slot.name, question.id_of_post, res
                    )
                    errors.append(f"{slot.name}: {type(res).__name__}: {res}")
                else:
                    _, reasoned = res
                    valid_predictions.append(reasoned)
                    valid_weights.append(slot.weight)
                    member_summary.append(
                        {
                            "slot": slot.name,
                            "family": slot.family,
                            "model": slot.model,
                            "weight": slot.weight,
                            "forecast": summarize_prediction(reasoned.prediction_value),
                        }
                    )

        await run_slots(self.bot_config.ensemble)

        used_fallback = False
        if not valid_predictions:
            # Every member failed: try cheap last-resort forecasters one at a time.
            for fb_slot in self._fallback_slots:
                logger.warning(
                    "All ensemble members failed on post %s; trying fallback %s.",
                    question.id_of_post,
                    fb_slot.model,
                )
                used_fallback = True
                await run_slots((fb_slot,))
                if valid_predictions:
                    break

        if not valid_predictions:
            raise RuntimeError(
                f"All ensemble and fallback models failed on post {question.id_of_post}: {errors}"
            )

        qid = self._qid(question)
        self._last_member_weights[qid] = valid_weights
        self._capture_context[qid] = {
            "members": member_summary,
            "errors": errors,
            "used_fallback": used_fallback,
            "research_chars": len(research),
        }

        return ResearchWithPredictions(
            research_report=research,
            summary_report="",
            errors=errors,
            predictions=valid_predictions,
        )

    def _record_capture(
        self, question: MetaculusQuestion, error: BaseException | None, comment_posted: bool | None
    ) -> None:
        """Append one row per forecast: every member value plus the aggregate and cost.

        A question that never got an aggregate (skipped, or every model failed) has no row.

        These rows are the raw material for later calibration (e.g. Platt scaling) once
        questions resolve, and for spotting members that fail or drift.
        """
        qid = self._qid(question)
        ctx = self._capture_context.pop(qid, {})
        if qid not in self._outcome:
            return
        aggregate, cost, not_posted = self._outcome.pop(qid)
        # Publishing that ended without an error is a published forecast; after an error it is
        # one only when Metaculus had accepted the forecast before that.
        published = self.published_here(question) or (
            bool(self.publish_reports_to_metaculus) and error is None and not_posted is None
        )
        if not published and not_posted is None and error is not None:
            not_posted = f"publishing failed: {type(error).__name__}: {error}"[:300]
        try:
            path = Path(self.bot_config.captures_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            errors = ctx.get("errors", [])
            row = {
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "post_id": question.id_of_post,
                "question_id": question.id_of_question,
                "question_type": type(question).__name__,
                "profile": self.bot_config.profile,
                "runner": self.bot_config.runner,
                "published": published,
                "not_posted_reason": None if published else not_posted,
                "comment_posted": comment_posted,
                "succeeded_members": ctx.get("members", []),
                "error_count": len(errors),
                "errors": [e[:300] for e in errors],
                "used_fallback": ctx.get("used_fallback", False),
                "research_chars": ctx.get("research_chars"),
                "aggregate": summarize_prediction(aggregate),
                "cost_usd": cost,
            }
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
        except Exception as exc:
            logger.debug("Capture write skipped: %s", exc)

    async def _aggregate_predictions(
        self,
        predictions: list[PredictionTypes],
        question: MetaculusQuestion,
    ) -> PredictionTypes:
        aggregate = await self._aggregate_core(predictions, question)
        # The cost is only known in here, inside the cost manager of this question.
        cost = _current_question_cost()
        try:
            await self._assert_may_post(question)
        except QuestionSkipped as skip:
            self._outcome[self._qid(question)] = (aggregate, cost, str(skip))
            raise
        self._outcome[self._qid(question)] = (aggregate, cost, None)
        if question.id_of_question is not None:
            self._sending[int(question.id_of_question)] = question
        return aggregate

    async def _aggregate_core(
        self,
        predictions: list[PredictionTypes],
        question: MetaculusQuestion,
    ) -> PredictionTypes:
        weights = self._last_member_weights.get(self._qid(question))

        if isinstance(question, BinaryQuestion):
            return aggregate_binary(
                [float(p) for p in predictions],  # type: ignore[arg-type]
                weights=weights,
                clip_min=self.bot_config.binary_clip_min,
                clip_max=self.bot_config.binary_clip_max,
            )
        if isinstance(question, MultipleChoiceQuestion):
            return aggregate_multiple_choice(
                predictions,  # type: ignore[arg-type]
                question=question,
                weights=weights,
                prob_floor=self.bot_config.mc_prob_floor,
            )
        if isinstance(question, (NumericQuestion, DateQuestion)):
            return aggregate_numeric_cdfs(
                predictions,  # type: ignore[arg-type]
                question=question,
                weights=weights,
                tail_humility_weight=self.bot_config.tail_humility_weight,
            )
        return await super()._aggregate_predictions(predictions, question)

    async def _reformat_answer(self, slot_name: str, reasoning: str, format_spec: str, extra: str = "") -> str:
        """Last parse rescue: a cheap model copies the member's final answer into the exact format."""
        tail = reasoning[-6000:]
        prompt = clean_indents(
            f"""
            Below is the end of a forecaster's written analysis. Copy the forecaster's FINAL
            answer into exactly this format and output nothing else:
            {format_spec}
            {extra}
            Rules: use the forecaster's own final numbers. If the final answer is cut off or
            missing, write the answer most consistent with the analysis. Plain numbers only,
            no markdown, no units words, no scientific notation.

            Analysis:
            {tail}
            """
        )
        try:
            out = await self._reformat_llm.invoke(prompt)
        except Exception as exc:
            logger.warning("Reformat rescue failed for %s: %s", slot_name, exc)
            return ""
        return out or ""

    def _bound_messages(self, question: NumericQuestion | DateQuestion) -> tuple[str, str]:
        if isinstance(question, NumericQuestion):
            upper = (
                question.nominal_upper_bound
                if question.nominal_upper_bound is not None
                else question.upper_bound
            )
            lower = (
                question.nominal_lower_bound
                if question.nominal_lower_bound is not None
                else question.lower_bound
            )
            unit = f" {question.unit_of_measure}" if question.unit_of_measure else ""
        else:
            upper = question.upper_bound.date().isoformat()
            lower = question.lower_bound.date().isoformat()
            unit = ""

        upper_msg = (
            f"The upper scale reference is {upper}{unit} (open upper bound: outcomes can exceed it)."
            if question.open_upper_bound
            else f"The outcome CANNOT be higher than {upper}{unit} (closed upper bound)."
        )
        lower_msg = (
            f"The lower scale reference is {lower}{unit} (open lower bound: outcomes can fall below it)."
            if question.open_lower_bound
            else f"The outcome CANNOT be lower than {lower}{unit} (closed lower bound)."
        )
        return lower_msg, upper_msg

    async def _run_forecast_on_binary(
        self, question: BinaryQuestion, research: str
    ) -> ReasonedPrediction[float]:
        slot_name, llm = self._active_forecaster_llm()
        prompt = build_binary_prompt(question, research)
        reasoning = await llm.invoke(prompt)
        _require_answer_text(reasoning, slot_name)

        prob: float | None = None
        try:
            parsed: BinaryPrediction = await structure_output(
                reasoning,
                BinaryPrediction,
                model=self._parser_llm,
                num_validation_samples=1,
            )
            prob = max(
                self.bot_config.binary_clip_min,
                min(self.bot_config.binary_clip_max, parsed.prediction_in_decimal),
            )
        except Exception as exc:
            logger.warning("Structured binary parse failed for %s: %s; using regex.", slot_name, exc)
            prob = fallback_parse_binary(reasoning)
        if prob is None:
            rescued = await self._reformat_answer(slot_name, reasoning, FORMAT_SPEC_BINARY)
            prob = fallback_parse_binary(rescued)

        if prob is None:
            raise ValueError(f"Could not parse binary probability from {slot_name} output.")
        return ReasonedPrediction(prediction_value=prob, reasoning=reasoning)

    async def _run_forecast_on_multiple_choice(
        self, question: MultipleChoiceQuestion, research: str
    ) -> ReasonedPrediction[PredictedOptionList]:
        slot_name, llm = self._active_forecaster_llm()
        prompt = build_multiple_choice_prompt(question, research)
        reasoning = await llm.invoke(prompt)
        _require_answer_text(reasoning, slot_name)

        parsed_list: PredictedOptionList | None = None
        parsing_instructions = clean_indents(
            f"""
            Every option_name MUST be one of these exact strings:
            {question.options}
            Include every option even if its probability is small or 0%.
            """
        )
        try:
            raw_list: RawOptionList = await structure_output(
                text_to_structure=reasoning,
                output_type=RawOptionList,
                model=self._parser_llm,
                num_validation_samples=1,
                additional_instructions=parsing_instructions,
            )
            raw_sum = raw_option_sum(raw_list)
            if not 0.5 <= raw_sum <= 1.5:
                raise ValueError(f"Parsed option probabilities sum to {raw_sum:.2f}; output looks broken.")
            parsed_list = canonicalize_option_list(
                raw_list, question.options, prob_floor=self.bot_config.mc_prob_floor
            )
        except Exception as exc:
            logger.warning("Structured MC parse failed for %s: %s; using regex.", slot_name, exc)
            parsed_list = fallback_parse_multiple_choice(reasoning, question.options)
        if parsed_list is None:
            spec = "\n".join(f"{opt}: XX%" for opt in question.options)
            rescued = await self._reformat_answer(
                slot_name, reasoning, spec, "Probabilities must sum to 100%."
            )
            parsed_list = fallback_parse_multiple_choice(rescued, question.options)

        if parsed_list is None:
            raise ValueError(f"Could not parse multiple-choice options from {slot_name} output.")
        return ReasonedPrediction(prediction_value=parsed_list, reasoning=reasoning)

    async def _run_forecast_on_numeric(
        self, question: NumericQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        slot_name, llm = self._active_forecaster_llm()
        lower_msg, upper_msg = self._bound_messages(question)
        prompt = build_numeric_prompt(question, research, lower_msg, upper_msg)
        reasoning = await llm.invoke(prompt)
        _require_answer_text(reasoning, slot_name)

        percentiles: list[Percentile] | None = None
        parsing_instructions = clean_indents(
            f"""
            Extract the single final percentile distribution for "{question.question_text}".
            Convert percentages or unit scales strictly to the units requested ({question.unit_of_measure}).
            Values must be strictly increasing from lowest percentile to highest percentile.
            """
        )
        try:
            percentiles = await structure_output(
                reasoning,
                list[Percentile],
                model=self._parser_llm,
                num_validation_samples=1,
                additional_instructions=parsing_instructions,
            )
            if len(percentiles) < MIN_PARSED_PERCENTILES:
                raise ValueError(f"parser returned only {len(percentiles)} percentile(s)")
        except Exception as exc:
            logger.warning("Structured numeric parse failed for %s: %s; using regex.", slot_name, exc)
            percentiles = fallback_parse_numeric_percentiles(reasoning)
        if not percentiles:
            rescued = await self._reformat_answer(
                slot_name,
                reasoning,
                FORMAT_SPEC_NUMERIC,
                f"Units: {question.unit_of_measure or 'as in the analysis'}. Values strictly increasing.",
            )
            percentiles = fallback_parse_numeric_percentiles(rescued)

        if not percentiles:
            raise ValueError(f"Could not parse numeric percentiles from {slot_name} output.")
        percentiles = clamp_percentiles_to_question(percentiles, question)
        dist = NumericDistribution.from_question(percentiles, question, standardize_cdf=True)
        return ReasonedPrediction(prediction_value=dist, reasoning=reasoning)

    async def _run_forecast_on_date(
        self, question: DateQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        slot_name, llm = self._active_forecaster_llm()
        lower_msg, upper_msg = self._bound_messages(question)
        prompt = build_date_prompt(question, research, lower_msg, upper_msg)
        reasoning = await llm.invoke(prompt)
        _require_answer_text(reasoning, slot_name)

        percentiles: list[Percentile] | None = None
        parsing_instructions = clean_indents(
            f"""
            Extract the single final chronological date percentile distribution for "{question.question_text}".
            Assume midnight UTC when no time is specified.
            """
        )
        try:
            date_percentiles: list[DatePercentile] = await structure_output(
                reasoning,
                list[DatePercentile],
                model=self._parser_llm,
                num_validation_samples=1,
                additional_instructions=parsing_instructions,
            )
            percentiles = [
                Percentile(percentile=dp.percentile, value=dp.value.timestamp())
                for dp in date_percentiles
            ]
            if len(percentiles) < MIN_PARSED_PERCENTILES:
                raise ValueError(f"parser returned only {len(percentiles)} percentile(s)")
        except Exception as exc:
            logger.warning("Structured date parse failed for %s: %s; using regex.", slot_name, exc)
            percentiles = fallback_parse_date_percentiles(reasoning)
        if not percentiles:
            rescued = await self._reformat_answer(
                slot_name, reasoning, FORMAT_SPEC_DATE, "Dates strictly increasing."
            )
            percentiles = fallback_parse_date_percentiles(rescued)

        if not percentiles:
            raise ValueError(f"Could not parse date percentiles from {slot_name} output.")
        percentiles = clamp_percentiles_to_question(percentiles, question)
        dist = NumericDistribution.from_question(percentiles, question, standardize_cdf=True)
        return ReasonedPrediction(prediction_value=dist, reasoning=reasoning)

    async def _run_forecast_on_conditional(
        self, question: ConditionalQuestion, research: str
    ) -> ReasonedPrediction[ConditionalPrediction]:
        parent_info = await self._make_prediction(question.parent, research)
        child_info = await self._make_prediction(question.child, research)
        yes_info = await self._make_prediction(question.question_yes, research)
        no_info = await self._make_prediction(question.question_no, research)
        prediction = ConditionalPrediction(
            parent=parent_info.prediction_value,  # type: ignore[arg-type]
            child=child_info.prediction_value,  # type: ignore[arg-type]
            prediction_yes=yes_info.prediction_value,  # type: ignore[arg-type]
            prediction_no=no_info.prediction_value,  # type: ignore[arg-type]
        )
        reasoning = (
            f"Parent: {parent_info.prediction_value}\n"
            f"Child: {child_info.prediction_value}\n"
            f"If Yes: {yes_info.prediction_value}\n"
            f"If No: {no_info.prediction_value}"
        )
        return ReasonedPrediction(prediction_value=prediction, reasoning=reasoning)
