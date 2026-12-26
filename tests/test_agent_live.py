"""Offline tests of the live agent: who may publish, the usage guard, and micro as the reserve."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
import requests
from forecasting_tools import BinaryQuestion, MetaculusClient

import main
from nebula_forecaster import agent_backend as ab
from nebula_forecaster import agent_forecaster as af
from nebula_forecaster.agent_forecaster import AgentForecaster, forecast_live
from nebula_forecaster.bot import NebulaForecaster
from nebula_forecaster.config import AGENT_MODEL, AGENT_RUNS, build_config
from nebula_forecaster.tournament_switch import load_switch

REAL_RUN_CLI = ab.run_cli  # the suite blocks it; one test runs it on a harmless program

PAGE = (
    "You are currently using your subscription to power your Claude Code usage\n\n"
    "Current week (all models): 12% used \u00b7 day 1 of 7 \u00b7 resets Dec 30 at 11pm (America/New_York)\n"
    "Current week (Fable): {fable}% used \u00b7 resets Dec 30 at 11pm (America/New_York)\n\n"
    "Last 24h \u00b7 5495 requests\n  91%  Start fresh when you switch tasks\n"
)
LIMITS = (
    "STATE_DIR", "USAGE_LOG", "DISABLED", "EMPTY_DIR", "DAY_CAP_USD", "TOTAL_CAP_USD",
    "KILL_SWITCH_ON_LIMIT", "MAX_FAILS_IN_ROW",
)  # fmt: skip


@pytest.fixture(autouse=True)
def _live_state(tmp_path, monkeypatch: pytest.MonkeyPatch):
    """The live limits in a temporary folder; everything is put back after the test."""
    for name in LIMITS:
        monkeypatch.setattr(ab, name, getattr(ab, name))
    monkeypatch.setenv("NEBULA_AGENT_STATE_DIR", str(tmp_path / "agent-live"))
    ab.use_live_limits()
    ab.ClaudeCliLlm.reset()
    yield
    ab.ClaudeCliLlm.reset()


@pytest.fixture
def mac_copy(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The switch file of the Mac: GitHub's copy with one word changed, the mode of the Fall rule."""
    rule = 'match = ["fall-futureeval-2026", "33121"]\nmode = "{}"\n'
    text = (Path(main.__file__).parent / "tournaments.toml").read_text(encoding="utf-8")
    assert text.count(rule.format("off")) == 1
    path = tmp_path / "mac-tournaments.toml"
    path.write_text(text.replace(rule.format("off"), rule.format("on")), encoding="utf-8")
    monkeypatch.setenv("NEBULA_TOURNAMENT_SWITCH_FILE", str(path))


def question(post: int, age: float = 5.0, window: float = 180.0, forecast: bool = False) -> BinaryQuestion:
    opened = datetime.now(UTC) - timedelta(minutes=age)
    made = BinaryQuestion(
        question_text=f"Will X happen in case {post}?",
        background_info="",
        resolution_criteria="Official release.",
        fine_print="",
        page_url=f"https://www.metaculus.com/questions/{post}/",
        id_of_post=post,
        id_of_question=post,
        open_time=opened,
        close_time=opened + timedelta(minutes=window),
    )
    made.already_forecasted = forecast
    return made


class Metaculus:
    """Stands for the site: what was published, by whom, and what the live check sees."""

    def __init__(self) -> None:
        self.posted: list[tuple[str, int]] = []
        self.texts: list[str] = []

    def seen(self, post: int) -> bool:
        return any(p == post for _, p in self.posted)


def wire(bot: NebulaForecaster, site: Metaculus, name: str) -> NebulaForecaster:
    async def live_check(q) -> bool:
        return site.seen(q.id_of_post)

    bot._forecast_already_posted = live_check  # type: ignore[method-assign]
    bot.site, bot.site_name = site, name  # type: ignore[attr-defined]
    return bot


@pytest.fixture
def site():
    """Publishing is caught at the library's own posting call, so the real path runs up to it."""
    holder = Metaculus()

    async def publish(report, *_: object, **__: object) -> None:
        name = "agent" if af.LIVE_NOTE in report.explanation else "micro"
        holder.posted.append((name, report.question.id_of_post))
        holder.texts.append(report.explanation)

    with patch("forecasting_tools.BinaryReport.publish_report_to_metaculus", publish):
        yield holder


def agent(tmp_path, site: Metaculus, answers, runner: str = "local") -> AgentForecaster:
    config = build_config("agent", min_balance_usd=0.0, runner=runner)
    config = af.replace(config, captures_path=str(tmp_path / "captures.jsonl"))
    calls: list[str] = []

    async def run(command, timeout):
        calls.append(command[2])
        value = answers(len(calls)) if callable(answers) else answers
        return value

    made = AgentForecaster(
        config,
        live=True,
        llm_factory=lambda slot: ab.ClaudeCliLlm(slot.name, model=slot.model.split("/", 1)[-1], runner=run),
    )
    made.tool_calls = calls  # type: ignore[attr-defined]
    return wire(made, site, "agent")  # type: ignore[return-value]


def micro(tmp_path, site: Metaculus, runner: str = "local") -> NebulaForecaster:
    config = build_config("micro", min_balance_usd=0.0, runner=runner)
    config = af.replace(config, captures_path=str(tmp_path / "captures.jsonl"))
    made = NebulaForecaster(config=config, publish_reports_to_metaculus=True)
    for llm in made._slot_llms.values():
        llm.invoke = AsyncMock(return_value="Probability: 40%")  # type: ignore[method-assign]
    return wire(made, site, "micro")


@pytest.fixture(autouse=True)
def _no_paid_calls():
    async def research(**_: object) -> str:
        return "### Research\nNothing new."

    with (
        patch("nebula_forecaster.bot.run_research_pipeline", research),
        patch("nebula_forecaster.bot.structure_output", AsyncMock(side_effect=RuntimeError("regex only"))),
    ):
        yield


def said(text: str, error: bool = False, status: str = "allowed", share: float = 0.1) -> tuple[str, None]:
    reset = datetime.now(UTC).timestamp() + 86400
    info = {"status": status, "unifiedWindows": {"seven_day": {"utilization": share, "resetsAt": reset}}}
    rows = [
        {"type": "rate_limit_event", "rate_limit_info": info},
        {"type": "result", "is_error": error, "result": text, "total_cost_usd": 0.55, "num_turns": 9},
    ]
    return "\n".join(json.dumps(r) for r in rows), None


def page(fable: int = 0, error: bool = False, week: int = 12, session: int | None = None):
    text = PAGE.format(fable=fable).replace("(all models): 12%", f"(all models): {week}%")
    if session is not None:
        text = text.replace("Current week (all", f"Current session: {session}% used\nCurrent week (all")

    async def run(command, timeout):
        assert command[1:3] == ["-p", "/usage"]
        return json.dumps({"type": "result", "is_error": error, "result": text}), None

    async def read() -> dict:
        return await ab.read_meter(runner=run)

    return read


# ---------------------------------------------------------------- who may use the subscription


def test_the_profile_is_three_runs_of_the_chosen_model_and_no_paid_model() -> None:
    config = build_config("agent")
    assert [slot.model for slot in config.ensemble] == [f"claude-cli/{AGENT_MODEL}"] * AGENT_RUNS
    assert config.fallback_forecaster_models == ()


def test_the_cloud_and_any_machine_not_named_are_refused(monkeypatch, tmp_path) -> None:
    tool = tmp_path / "claude"
    tool.write_text("#!/bin/sh\n")
    tool.chmod(0o755)
    monkeypatch.setattr(ab, "CLAUDE_BIN", str(tool))
    assert "NEBULA_AGENT_LIVE" in (ab.not_ready_reason("local") or "")
    monkeypatch.setenv("NEBULA_AGENT_LIVE", "1")
    assert ab.not_ready_reason("local") is None and ab.not_ready_reason("any") is None
    assert "cloud" in (ab.not_ready_reason("cloud") or "")
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    assert "cloud" in (ab.not_ready_reason("any") or "")
    monkeypatch.delenv("GITHUB_ACTIONS")
    monkeypatch.setattr(ab, "CLAUDE_BIN", str(tmp_path / "gone"))
    assert "not found" in (ab.not_ready_reason("local") or "")


def test_the_repository_file_keeps_the_cloud_out_of_fall_and_leaves_minibench_on() -> None:
    """GitHub's copy is what the cloud reads, and the cloud can only run the paid profile."""
    switch = load_switch(Path(main.__file__).parent / "tournaments.toml")
    assert switch.problem in (None, "")
    for tid in ("fall-futureeval-2026", "33121", 33121):
        assert switch.decide(tid)[0] == "off"
    playing, paused = main.apply_tournament_switch([33121, "minibench", "market-pulse-26q4"], switch)
    assert playing == ["minibench"]
    assert [tid for tid, _ in paused] == [33121, "market-pulse-26q4"]
    assert switch.rule_for("minibench").profile == "agent"
    assert switch.rule_for("minibench").max_questions == 74
    for tid in ("market-pulse-26q4", "market-pulse-27q1", "spring-futureeval-2027", "anything-else"):
        assert switch.decide(tid)[0] == "off"


def test_the_copy_of_the_mac_puts_the_agent_on_fall_and_minibench_only(mac_copy) -> None:
    switch = load_switch()
    assert switch.problem in (None, "")
    for tid in ("fall-futureeval-2026", "33121", "minibench"):
        assert switch.decide(tid)[0] == "on" and switch.rule_for(tid).profile == "agent"
    for tid in ("market-pulse-26q4", "market-pulse-27q1", "spring-futureeval-2027", "anything-else"):
        assert switch.decide(tid)[0] == "off"


def test_only_a_live_agent_may_publish() -> None:
    config = build_config("agent")
    with pytest.raises(ValueError):
        AgentForecaster(config, publish_reports_to_metaculus=True)
    assert AgentForecaster(config).publish_reports_to_metaculus is False
    live = AgentForecaster(config, live=True)
    assert live.publish_reports_to_metaculus and live.skip_previously_forecasted_questions


# ---------------------------------------------------------------- the usage page


def test_the_usage_page_is_read_window_by_window() -> None:
    assert ab.parse_meter(PAGE.format(fable=7)) == {
        "Current week (all models)": 0.12,
        "Current week (Fable)": 0.07,
    }
    assert ab.parse_meter("Not logged in") == {}


@pytest.mark.asyncio
async def test_the_stop_line_holds_on_the_window_of_the_model_until_a_new_reading() -> None:
    now = datetime.now(UTC)
    await page(70)()
    rows = ab.read_usage()
    assert "Fable" in ab.blocked_reason(rows, now) and "70%" in ab.blocked_reason(rows, now)
    await page(error=True)()  # a failed reading does not lift the stop
    assert "Fable" in ab.blocked_reason(ab.read_usage(), now)
    await page(3)()
    rows = ab.read_usage()
    assert ab.blocked_reason(rows, now) is None
    assert ab.summarize_usage(rows)["runs"] == 0  # readings are not runs


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "missing"),
    [
        ("Current session: 5% used", "all models and fable"),
        ("Current week (all models): 12% used", "fable"),
        ("Current week (Fable): 12% used", "all models"),
        ("Current week (all models): 12% used\nCurrent week (Fable) 85% used", "fable"),
    ],
)
async def test_a_page_without_both_weeks_is_not_a_reading(tmp_path, site, text: str, missing: str) -> None:
    async def run(command, timeout):
        return json.dumps({"type": "result", "result": text}), None

    await page(90)()
    assert (await ab.read_meter(runner=run))["error"].endswith(f"the week of {missing}")
    if "fable" in missing:  # a page that does not show this window does not lift its stop
        assert "Fable" in ab.blocked_reason(ab.read_usage(), datetime.now(UTC))
    await page(1)()
    bot, reserve = agent(tmp_path, site, said("x\nProbability: 30%")), micro(tmp_path, site)
    await forecast_live([question(1)], bot, reserve, meter=lambda: ab.read_meter(runner=run))
    assert bot.tool_calls == [] and site.posted == [("micro", 1)]


@pytest.mark.parametrize("line", ["null", "[]", "5", "{", '{"slot": "meter", "utilization": 3}', '{"ts": 7, "list_price_usd": "x"}'])
def test_odd_lines_in_the_log_do_not_stop_the_guard(line: str) -> None:
    ab.USAGE_LOG.parent.mkdir(parents=True, exist_ok=True)
    ab.USAGE_LOG.write_text(line + "\n")
    assert ab.blocked_reason(ab.read_usage(), datetime.now(UTC)) is None
    ab.append_usage({"ts": datetime.now(UTC).isoformat(), "utilization": {"seven_day": 0.8}, "resets_at": {"seven_day": "soon"}})
    assert "seven_day" in ab.blocked_reason(ab.read_usage(), datetime.now(UTC))


def test_a_reset_time_written_as_text_is_understood() -> None:
    now = datetime.now(UTC)
    for hours, held in ((5, True), (-5, False)):
        reset = (now + timedelta(hours=hours)).isoformat().replace("+00:00", "Z")
        row = {"ts": (now - timedelta(hours=9)).isoformat(), "utilization": {"w": 0.9}, "resets_at": {"w": reset}}
        assert (ab.blocked_reason([row], now) is not None) is held


# ---------------------------------------------------------------- the live flow


@pytest.mark.asyncio
async def test_an_error_in_the_guard_goes_to_the_reserve(tmp_path, site) -> None:
    bot, reserve = agent(tmp_path, site, said("x\nProbability: 30%")), micro(tmp_path, site)
    await forecast_live([question(1)], bot, reserve, meter=AsyncMock(side_effect=OSError("disk full")))
    assert bot.tool_calls == [] and site.posted == [("micro", 1)]


@pytest.mark.asyncio
async def test_an_error_of_the_whole_agent_goes_to_the_reserve(tmp_path, site) -> None:
    bot, reserve = agent(tmp_path, site, ""), micro(tmp_path, site)
    bot.forecast_questions = AsyncMock(side_effect=RuntimeError("broken"))
    await forecast_live([question(1)], bot, reserve, meter=page())
    assert site.posted == [("micro", 1)]


@pytest.mark.asyncio
async def test_the_usage_page_gets_a_second_try_and_an_old_reading_is_not_enough(tmp_path, site) -> None:
    await page()()  # a good reading of an earlier batch
    bot, reserve = agent(tmp_path, site, said("x\nProbability: 30%")), micro(tmp_path, site)
    reads = []

    async def second_time_good() -> dict:
        reads.append(1)
        return await page(error=len(reads) == 1)()

    await forecast_live([question(1)], bot, reserve, meter=second_time_good)
    await forecast_live([question(2)], bot, reserve, meter=page(error=True))
    assert len(reads) == 2 and site.posted == [("agent", 1), ("micro", 2)]


@pytest.mark.asyncio
async def test_paid_extra_usage_counts_as_a_limit(tmp_path, site) -> None:
    text, _ = said("x\nProbability: 30%")
    bot = agent(tmp_path, site, (text.replace('"status"', '"isUsingOverage": true, "status"'), None))
    await forecast_live([question(1), question(2)], bot, micro(tmp_path, site), meter=page())
    assert len(bot.tool_calls) <= ab.MAX_PARALLEL_RUNS and ab.ClaudeCliLlm.real_limit
    assert "usage limit" in ab.blocked_reason(ab.read_usage(), datetime.now(UTC))


@pytest.mark.asyncio
async def test_a_low_balance_does_not_hold_back_the_agent(tmp_path, site) -> None:
    bot, reserve = agent(tmp_path, site, said("x\nProbability: 30%")), micro(tmp_path, site)
    bot.bot_config = af.replace(bot.bot_config, min_balance_usd=15.5)
    with patch("nebula_forecaster.bot.check_openrouter_balance", AsyncMock(return_value={"effective_remaining": 15.8})):
        await forecast_live([question(1), question(2)], bot, reserve, meter=page())
    assert sorted(site.posted) == [("agent", 1), ("agent", 2)]


@pytest.mark.asyncio
async def test_the_agent_publishes_and_the_reserve_stays_idle(tmp_path, site) -> None:
    bot, reserve = agent(tmp_path, site, said("Because.\nProbability: 30%")), micro(tmp_path, site)
    out = await forecast_live([question(1), question(2)], bot, reserve, meter=page())
    assert sorted(site.posted) == [("agent", 1), ("agent", 2)] and len(out) == 2
    assert len(bot.tool_calls) == 2 * AGENT_RUNS
    assert all(llm.invoke.await_count == 0 for llm in reserve._slot_llms.values())
    rows = af.read_rows(tmp_path / "captures.jsonl")
    assert [(r["profile"], r["published"], r["runner"]) for r in rows] == [("agent", True, "local")] * 2
    assert af.NO_BRIEF not in out[0].explanation  # an instruction to the model is not for readers


@pytest.mark.asyncio
async def test_the_reserve_takes_only_what_the_agent_failed_on(tmp_path, site) -> None:
    bot = agent(tmp_path, site, said("x\nProbability: 30%"))
    good = bot._slot_llms["agent_1"].invoke

    for llm in bot._slot_llms.values():

        async def invoke(prompt: str) -> str:
            if bot.failing:
                raise RuntimeError("no answer after 600 s; stopped")
            return await good(prompt)

        llm.invoke = invoke
    bot.failing = False
    reserve = micro(tmp_path, site)
    await forecast_live([question(1)], bot, reserve, meter=page())
    bot.failing = True
    await forecast_live([question(2)], bot, reserve, meter=page())
    assert site.posted == [("agent", 1), ("micro", 2)]


@pytest.mark.asyncio
async def test_a_usage_limit_hands_over_at_once_and_backs_off_without_a_kill_switch(tmp_path, site) -> None:
    bot = agent(tmp_path, site, said("Claude usage limit reached.", error=True, status="rejected"))
    reserve = micro(tmp_path, site)
    await forecast_live([question(1), question(2)], bot, reserve, meter=page())
    assert sorted(site.posted) == [("micro", 1), ("micro", 2)]
    assert len(bot.tool_calls) <= ab.MAX_PARALLEL_RUNS
    assert not ab.DISABLED.exists()
    ab.ClaudeCliLlm.reset()  # the next run is a new process
    rows, now = ab.read_usage(), datetime.now(UTC)
    assert "usage limit" in ab.blocked_reason(rows, now)
    await page()()
    assert ab.blocked_reason(ab.read_usage(), now + timedelta(hours=5, minutes=1)) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("why", ["share", "no page", "kill switch"])
async def test_a_guard_starts_no_run_and_micro_forecasts(tmp_path, site, why: str) -> None:
    bot, reserve = agent(tmp_path, site, said("x\nProbability: 30%")), micro(tmp_path, site)
    if why == "kill switch":
        ab.DISABLED.parent.mkdir(parents=True, exist_ok=True)
        ab.DISABLED.write_text("stopped by a person\n")
    meter = page(71) if why == "share" else page(error=why == "no page")
    await forecast_live([question(1)], bot, reserve, meter=meter)
    assert bot.tool_calls == [] and site.posted == [("micro", 1)]


@pytest.mark.asyncio
async def test_a_broken_tool_is_given_up_after_three_failures(tmp_path, site) -> None:
    bot = agent(tmp_path, site, ("", "exit 1: Please run /login"))
    reserve = micro(tmp_path, site)
    await forecast_live([question(n) for n in range(1, 7)], bot, reserve, meter=page())
    assert sorted(site.posted) == [("micro", n) for n in range(1, 7)]
    assert len(bot.tool_calls) <= ab.LIVE_MAX_FAILS_IN_ROW + ab.MAX_PARALLEL_RUNS
    assert "in a row" in ab.ClaudeCliLlm.limit_reason


@pytest.mark.asyncio
async def test_forecast_and_out_of_window_questions_are_left_alone(tmp_path, site) -> None:
    bot, reserve = agent(tmp_path, site, said("x\nProbability: 30%")), micro(tmp_path, site)
    never = AsyncMock(side_effect=AssertionError("nothing is due: the tool must not start"))
    out = await forecast_live([question(1, forecast=True), question(2, age=100)], bot, reserve, meter=never)
    assert out == [] and site.posted == [] and bot.tool_calls == []


@pytest.mark.asyncio
async def test_a_question_near_its_end_goes_straight_to_the_reserve(tmp_path, site) -> None:
    bot, reserve = agent(tmp_path, site, said("x\nProbability: 30%")), micro(tmp_path, site)
    never = AsyncMock(side_effect=AssertionError("the tool must not start"))
    await forecast_live([question(1, age=160)], bot, reserve, meter=never)
    assert site.posted == [("micro", 1)] and bot.tool_calls == []


@pytest.mark.asyncio
async def test_a_forecast_that_appeared_meanwhile_is_never_repeated(tmp_path, site) -> None:
    """The cloud posts while the agent works: neither the agent nor the reserve posts over it."""

    def answers(count: int):
        if not site.seen(1):
            site.posted.append(("cloud", 1))
        return said("x\nProbability: 30%")

    bot, reserve = agent(tmp_path, site, answers), micro(tmp_path, site)
    await forecast_live([question(1)], bot, reserve, meter=page())
    assert site.posted == [("cloud", 1)]
    assert all(llm.invoke.await_count == 0 for llm in reserve._slot_llms.values())


@pytest.mark.asyncio
async def test_a_mac_that_slept_during_the_last_check_does_not_post(tmp_path, site) -> None:
    due = question(1, age=50)
    bot, reserve = agent(tmp_path, site, said("x\nProbability: 30%")), micro(tmp_path, site)
    checks = []

    async def check(q) -> bool:
        checks.append(1)
        if len(checks) == 2:  # the check before posting took 90 minutes and then failed
            q.open_time -= timedelta(minutes=90)
        return False

    bot._forecast_already_posted = check
    await forecast_live([due], bot, reserve, meter=page())
    assert len(checks) == 2 and site.posted == []


# ---------------------------------------------------------------- what the site accepted


@pytest.fixture
def wire_calls(monkeypatch):
    """The two calls of the library that reach Metaculus, each failing as often as told."""
    seen = SimpleNamespace(forecasts=[], comments=[], refuse_forecasts=0, refuse_comments=0)

    def forecast(self, question_id: int, payload: dict) -> None:
        if seen.refuse_forecasts:
            seen.refuse_forecasts -= 1
            raise RuntimeError("400 bad request")
        seen.forecasts.append(question_id)

    def comment(self, post_id: int, text: str, *_: object, **__: object) -> None:
        if seen.refuse_comments:
            seen.refuse_comments -= 1
            raise RuntimeError("503 try later")
        seen.comments.append((post_id, "agent" if af.LIVE_NOTE in text else "micro"))

    monkeypatch.setattr(MetaculusClient, "_post_question_prediction", forecast)
    monkeypatch.setattr(MetaculusClient, "post_question_comment", comment)
    monkeypatch.setattr("nebula_forecaster.bot.COMMENT_RETRY_SECONDS", (0.0, 0.0, 0.0))
    return seen


def last_rows(tmp_path) -> list[tuple]:
    rows = af.read_rows(tmp_path / "captures.jsonl")
    return [(r["profile"], r["published"], r["comment_posted"]) for r in rows]


@pytest.mark.asyncio
@pytest.mark.parametrize("refused", [0, 1, 3, 4])
async def test_a_failed_comment_is_sent_again_and_never_a_second_forecast(tmp_path, wire_calls, refused: int) -> None:
    blind = Metaculus()  # the live check never sees the forecast: only the bot's own record does
    wire_calls.refuse_comments = refused
    bot, reserve = agent(tmp_path, blind, said("x\nProbability: 30%")), micro(tmp_path, blind)
    await forecast_live([question(1)], bot, reserve, meter=page())
    assert wire_calls.forecasts == [1]
    kept = tmp_path / "unsent-comments" / "1-1.md"
    if refused < 4:
        assert wire_calls.comments == [(1, "agent")] and not kept.exists()
    else:
        assert wire_calls.comments == [] and af.LIVE_NOTE in kept.read_text()
    assert last_rows(tmp_path) == [("agent", True, refused < 4)]


@pytest.mark.asyncio
async def test_a_refused_forecast_goes_to_the_reserve_and_the_row_says_so(tmp_path, wire_calls) -> None:
    wire_calls.refuse_forecasts = 1
    bot, reserve = agent(tmp_path, Metaculus(), said("x\nProbability: 30%")), micro(tmp_path, Metaculus())
    await forecast_live([question(1)], bot, reserve, meter=page())
    assert wire_calls.forecasts == [1] and wire_calls.comments == [(1, "micro")]
    assert last_rows(tmp_path) == [("agent", False, None), ("micro", True, True)]
    assert "publishing failed" in af.read_rows(tmp_path / "captures.jsonl")[0]["not_posted_reason"]


# ---------------------------------------------------------------- the request itself


@pytest.fixture
def web(monkeypatch):
    """Only the web is replaced: each forecast request gets the next answer, then only good ones."""
    seen = SimpleNamespace(sent=[], answers=[], waits=[], asleep=None)

    def post(url: str, json=None, **_: object) -> requests.Response:
        if url.endswith("/questions/forecast/"):
            seen.sent.append(json[0]["question"])
            if seen.answers:
                answer = seen.answers.pop(0)
                if isinstance(answer, Exception):
                    raise answer
                made = requests.Response()
                made.status_code, made._content, made.url = answer, b"{}", url
                return made
        good = requests.Response()
        good.status_code, good._content = 201, b"{}"
        return good

    def wait(seconds: float = 0.0) -> None:
        seen.waits.append(seconds)
        if seen.asleep:
            seen.asleep(len(seen.waits))

    monkeypatch.setenv("METACULUS_TOKEN", "x")
    monkeypatch.setattr("forecasting_tools.helpers.metaculus_client.requests.post", post)
    monkeypatch.setattr(MetaculusClient, "_sleep_between_requests", lambda self: wait())
    monkeypatch.setattr("forecasting_tools.util.misc.time.sleep", wait)
    return seen


def pair(tmp_path, on_site) -> tuple[AgentForecaster, NebulaForecaster]:
    """An agent and its reserve that look at the site through `on_site` after a lost answer."""

    def look(post_id: int, question_id: int | None = None):
        there = on_site(post_id) if callable(on_site) else on_site
        return None if there is None else question(post_id, forecast=there)

    bots = agent(tmp_path, Metaculus(), said("x\nProbability: 30%")), micro(tmp_path, Metaculus())
    for bot in bots:
        bot._fetch_live_question = look  # type: ignore[method-assign]
    return bots


@pytest.mark.asyncio
@pytest.mark.parametrize("wake_at", [1, 2, 3])
async def test_a_mac_that_slept_right_before_the_request_does_not_send_it(tmp_path, web, wake_at: int) -> None:
    """The library waits before each request and between tries; the window is read after that."""
    due = question(1, age=50)

    def asleep(count: int) -> None:
        if count == wake_at:
            due.open_time -= timedelta(minutes=90)

    web.asleep, web.answers = asleep, [requests.ConnectionError("no network")] * (wake_at // 2)
    await forecast_live([due], *pair(tmp_path, False), meter=page())
    assert len(web.sent) == wake_at // 2  # nothing leaves after the sleep, from either bot
    assert [r["published"] for r in af.read_rows(tmp_path / "captures.jsonl")] == [False]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("answers", "on_site", "rows"),
    [
        ([requests.ReadTimeout("no answer")] * 4, True, [("agent", True, True)]),
        ([requests.ReadTimeout("no answer")] * 4, False, [("agent", False, None), ("micro", True, True)]),
        ([requests.ReadTimeout("no answer")] * 4, None, [("agent", False, None)]),
        ([502] * 4, True, [("agent", True, True)]),
        ([requests.ReadTimeout("no answer")], None, [("agent", True, True)]),  # the second try worked
        ([400], True, [("agent", False, None), ("micro", True, True)]),  # a clear no needs no look
    ],
)
async def test_a_forecast_without_a_clear_answer_is_looked_up(tmp_path, web, answers, on_site, rows) -> None:
    web.answers = list(answers)
    await forecast_live([question(1)], *pair(tmp_path, on_site), meter=page())
    assert last_rows(tmp_path) == rows


@pytest.mark.asyncio
async def test_a_site_that_cannot_be_read_leaves_the_question_to_the_cloud(tmp_path, web) -> None:
    def down(post_id: int) -> bool:
        raise requests.ConnectionError("site down")

    web.answers = [requests.ReadTimeout("no answer")] * 4
    bot, reserve = pair(tmp_path, down)
    await forecast_live([question(1), question(2)], bot, reserve, meter=page())
    rows = {(r["profile"], r["post_id"]): r["published"] for r in af.read_rows(tmp_path / "captures.jsonl")}
    assert not any(profile == "micro" for profile, _ in rows)
    assert all(bot.published_here(question(n)) or bot.fate_unclear(question(n)) for n in (1, 2))


@pytest.mark.asyncio
async def test_a_long_batch_reads_the_usage_page_again_and_stops_at_the_line(tmp_path, site) -> None:
    shares, size = iter([10, 40, 71]), af.LIVE_QUESTIONS_PER_READING
    reads = []

    async def rising() -> dict:
        reads.append(1)
        return await page(next(shares))()

    bot, reserve = agent(tmp_path, site, said("x\nProbability: 30%")), micro(tmp_path, site)
    await forecast_live([question(n) for n in range(1, 4 * size)], bot, reserve, meter=rising)
    by_agent = sorted(post for name, post in site.posted if name == "agent")
    by_micro = sorted(post for name, post in site.posted if name == "micro")
    assert by_agent == list(range(1, 2 * size + 1)) and by_micro == list(range(2 * size + 1, 4 * size))
    assert len(reads) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize(("fable", "week", "runs"), [(49, 49, 3), (50, 12, 1), (69, 12, 1), (10, 55, 1)])
async def test_from_half_of_a_week_on_the_agent_makes_one_run(tmp_path, site, fable, week, runs) -> None:
    bot, reserve = agent(tmp_path, site, said("x\nProbability: 30%")), micro(tmp_path, site)
    await forecast_live([question(1)], bot, reserve, meter=page(fable, week=week))
    assert len(bot.tool_calls) == runs and site.posted == [("agent", 1)]


@pytest.mark.asyncio
async def test_a_session_of_a_few_hours_does_not_take_runs_away(tmp_path, site) -> None:
    bot, reserve = agent(tmp_path, site, said("x\nProbability: 30%")), micro(tmp_path, site)
    await forecast_live([question(1)], bot, reserve, meter=page(7, session=65))
    (reading,) = [r for r in ab.read_usage() if r["slot"] == ab.METER_SLOT]
    assert len(reading["utilization"]) == 3 and len(bot.tool_calls) == AGENT_RUNS


def test_only_a_reading_of_the_last_day_takes_runs_away() -> None:
    now = datetime.now(UTC)

    def read(hours: float, share: float, **more) -> dict:
        week = {"Current week (all models)": share}
        return {"ts": (now - timedelta(hours=hours)).isoformat(), "slot": "meter", "utilization": week, **more}

    assert "60%" in (ab.light_reason([read(1, 0.6)], now) or "")
    assert ab.light_reason([read(25, 0.6)], now) is None
    assert ab.light_reason([read(2, 0.6), read(1, 0.03)], now) is None  # the newest one counts
    assert ab.light_reason([read(2, 0.6), read(1, 0.03, error="not shown")], now)
    assert ab.light_reason([], now) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(("fable", "broken", "runs"), [(0, 0, 3), (0, 1, 2), (0, 2, 1), (60, 0, 1), (60, 1, 1)])
async def test_the_comment_says_if_one_run_or_several_made_the_forecast(
    tmp_path, site, fable: int, broken: int, runs: int
) -> None:
    def answers(call: int):
        return said("broken", error=True) if call <= broken else said("x\nProbability: 30%")

    bot, reserve = agent(tmp_path, site, answers), micro(tmp_path, site)
    await forecast_live([question(1)], bot, reserve, meter=page(fable))
    (row,), (text,) = af.read_rows(tmp_path / "captures.jsonl"), site.texts
    assert len(row["succeeded_members"]) == runs and af.LIVE_NOTE in text
    assert (af.SEVERAL_RUNS_NOTE in text, af.ONE_RUN_NOTE in text) == (runs > 1, runs == 1)


def test_the_runs_left_out_stand_before_a_profiles_own_reserve_models() -> None:
    config = af.replace(build_config("agent", min_balance_usd=0.0), fallback_forecaster_models=("a/b",))
    bot = AgentForecaster(config, live=True)
    for count, waiting in ((None, []), (1, ["agent_2", "agent_3"]), (None, [])):
        bot.use_runs(count)
        assert [slot.name for slot in bot._fallback_slots] == [*waiting, "fallback_0"]


@pytest.mark.asyncio
async def test_with_one_run_a_question_the_other_runs_stand_in_before_micro(tmp_path, site) -> None:
    def answers(call: int):
        return said("broken", error=True) if call == 1 else said("x\nProbability: 30%")

    bot, reserve = agent(tmp_path, site, answers), micro(tmp_path, site)
    await forecast_live([question(1)], bot, reserve, meter=page(60))
    assert len(bot.tool_calls) == 2 and site.posted == [("agent", 1)]
    (row,) = af.read_rows(tmp_path / "captures.jsonl")
    assert [m["slot"] for m in row["succeeded_members"]] == ["agent_2"] and row["used_fallback"]


@pytest.mark.asyncio
async def test_a_new_week_brings_all_the_runs_back(tmp_path, site) -> None:
    shares, size = iter([60, 3]), af.LIVE_QUESTIONS_PER_READING

    async def falling() -> dict:
        return await page(next(shares))()

    bot, reserve = agent(tmp_path, site, said("x\nProbability: 30%")), micro(tmp_path, site)
    await forecast_live([question(n) for n in range(1, size + 2)], bot, reserve, meter=falling)
    assert len(bot.tool_calls) == size + AGENT_RUNS
    assert {name for name, _ in site.posted} == {"agent"} and len(site.posted) == size + 1


def test_a_full_day_of_a_round_stays_under_the_live_caps() -> None:
    """About 34 questions of three runs at US$1.04 were counted for a MiniBench day with Fall."""
    now = datetime.now(UTC)
    row = {"ts": now.isoformat(), "slot": "agent_1", "list_price_usd": 1.04}
    assert ab.blocked_reason([row] * (37 * AGENT_RUNS), now) is None
    assert "today" in (ab.blocked_reason([row] * 200, now) or "")


# ---------------------------------------------------------------- the tool itself


@pytest.mark.asyncio
async def test_a_timeout_does_not_wait_for_a_child_that_holds_the_output(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(ab, "KILL_WAIT_SECONDS", 0.3)
    child = "import os, time\nif os.fork() == 0:\n    os.setsid(); time.sleep(4); os._exit(0)\ntime.sleep(4)"
    started = time.monotonic()
    text, error = await REAL_RUN_CLI([sys.executable, "-c", child], 0.5)
    assert text == "" and "stopped" in error and time.monotonic() - started < 3


# ---------------------------------------------------------------- main.py


def run_args(**changes) -> argparse.Namespace:
    values = {
        "check_balance": False, "dry_run": False, "claims_only": False, "profile": "micro",
        "max_cost_usd": None, "min_balance_usd": 15.5, "runner": "local", "mode": "tournament",
        "only_posts": None, "agent_backend": None, "agent_fallback": "run", "limit": None,
        "live": False,
    }  # fmt: skip
    return argparse.Namespace(**{**values, **changes})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("changes", "live", "uses_agent"),
    [
        ({}, "1", True),
        ({"runner": "any"}, "1", True),
        ({}, "", False),  # a machine that was not named
        ({"runner": "cloud"}, "1", False),
        ({"dry_run": True}, "1", False),
        ({"claims_only": True}, "1", False),
    ],
)
async def test_which_run_uses_the_agent(monkeypatch, mac_copy, changes, live: str, uses_agent: bool) -> None:
    monkeypatch.setenv("METACULUS_TOKEN", "x")
    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    monkeypatch.setenv("NEBULA_AGENT_LIVE", live)
    monkeypatch.setattr(ab, "tool_path", lambda: "/x/claude")
    rich = AsyncMock(return_value={"status": "ok", "effective_remaining": 100.0, "usage": 1.0})
    with_agent = AsyncMock(return_value=[])
    without = AsyncMock(return_value=[])
    with (
        patch.object(main, "check_openrouter_balance", rich),
        patch.object(main, "cloud_armed_now", lambda: (True, "test")),
        patch.object(main, "MetaculusClient"),
        patch.object(main, "_discover_active_tournaments", lambda client: ["fall-futureeval-2026"]),
        patch.object(main, "_forecast_tournament_with_agent", with_agent),
        patch.object(main, "_forecast_tournament", without),
    ):
        assert await main._run(run_args(**changes)) == 0
    assert (with_agent.await_count, without.await_count) == ((1, 0) if uses_agent else (0, 1))
    if uses_agent:
        bot, reserve = with_agent.await_args.args[:2]
        assert isinstance(bot, AgentForecaster) and bot.live and bot.publish_reports_to_metaculus
        assert reserve.bot_config.profile == "micro" and reserve.publish_reports_to_metaculus
        assert bot.bot_config.runner == reserve.bot_config.runner == run_args(**changes).runner
    else:
        only = without.await_args.args[0]
        assert not isinstance(only, AgentForecaster) and only.bot_config.profile == "micro"


@pytest.mark.asyncio
async def test_a_cloud_run_never_reaches_fall(monkeypatch) -> None:
    """The cloud reads GitHub's copy: it asks for MiniBench only, and only with `micro`."""
    monkeypatch.setenv("METACULUS_TOKEN", "x")
    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    rich = AsyncMock(return_value={"status": "ok", "effective_remaining": 100.0, "usage": 1.0})
    asked = AsyncMock(return_value=[])
    with (
        patch.object(main, "check_openrouter_balance", rich),
        patch.object(main, "cloud_armed_now", lambda: (True, "test")),
        patch.object(main, "MetaculusClient"),
        patch.object(main, "count_forecast_questions", lambda tid: 0),
        patch.object(main, "_discover_active_tournaments", lambda c: [33121, "minibench", "market-pulse-26q4"]),
        patch.object(main, "_forecast_tournament", asked),
    ):
        assert await main._run(run_args(runner="cloud")) == 0
    assert [call.args[2] for call in asked.await_args_list] == ["minibench"]
    assert asked.await_args.args[0].bot_config.profile == "micro"


@pytest.mark.asyncio
async def test_the_agent_is_not_a_profile_of_the_command_line(monkeypatch) -> None:
    with pytest.raises(SystemExit):
        main.parse_args(["--profile", "agent"])
    monkeypatch.setenv("METACULUS_TOKEN", "x")
    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    assert await main._run(run_args(profile="agent")) == 2


@pytest.mark.asyncio
async def test_named_posts_need_a_clear_word_to_publish(monkeypatch) -> None:
    monkeypatch.setenv("METACULUS_TOKEN", "x")
    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    never = AsyncMock(side_effect=AssertionError("must stop before any call"))
    with patch.object(main, "check_openrouter_balance", never):
        assert await main._run(run_args(only_posts=[7])) == 2
        for word in ("dry_run", "claims_only", "live"):
            with pytest.raises(AssertionError):
                await main._run(run_args(only_posts=[7], **{word: True}))
    assert main.parse_args(["--only-posts", "7", "--live"]).live is True
    assert main.parse_args([]).live is False


@pytest.mark.asyncio
async def test_an_agent_that_cannot_be_built_leaves_the_work_to_micro(monkeypatch, mac_copy) -> None:
    monkeypatch.setenv("METACULUS_TOKEN", "x")
    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    monkeypatch.setenv("NEBULA_AGENT_LIVE", "1")
    monkeypatch.setattr(ab, "tool_path", lambda: "/x/claude")
    rich = AsyncMock(return_value={"status": "ok", "effective_remaining": 100.0, "usage": 1.0})
    without = AsyncMock(return_value=[])
    with (
        patch.object(main, "check_openrouter_balance", rich),
        patch.object(main, "MetaculusClient"),
        patch.object(main, "_discover_active_tournaments", lambda c: ["fall-futureeval-2026"]),
        patch.object(af, "AgentForecaster", side_effect=OSError("disk full")),
        patch.object(main, "_forecast_tournament", without),
    ):
        assert await main._run(run_args()) == 0
    assert without.await_args.args[0].bot_config.profile == "micro"


@pytest.mark.asyncio
async def test_one_tournament_that_breaks_does_not_stop_the_others(monkeypatch, mac_copy) -> None:
    monkeypatch.setenv("METACULUS_TOKEN", "x")
    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    monkeypatch.setenv("NEBULA_AGENT_LIVE", "1")
    monkeypatch.setattr(ab, "tool_path", lambda: "/x/claude")
    rich = AsyncMock(return_value={"status": "ok", "effective_remaining": 100.0, "usage": 1.0})
    reached = AsyncMock(side_effect=[OSError("disk full"), []])
    with (
        patch.object(main, "check_openrouter_balance", rich),
        patch.object(main, "MetaculusClient"),
        patch.object(main, "count_forecast_questions", lambda tid: 0),
        patch.object(main, "_discover_active_tournaments", lambda c: ["fall-futureeval-2026", "minibench"]),
        patch.object(main, "_forecast_tournament_with_agent", reached),
    ):
        assert await main._run(run_args()) == 1  # still a failed run for the alert
    assert [call.args[3] for call in reached.await_args_list] == ["fall-futureeval-2026", "minibench"]


@pytest.mark.asyncio
async def test_the_cap_limits_the_agent_batch() -> None:
    questions = [question(1, forecast=True), question(2), question(3), question(4)]
    client = SimpleNamespace(get_all_open_questions_from_tournament=lambda tid: questions)
    live = AsyncMock(return_value=[])
    with patch.object(af, "forecast_live", live):
        await main._forecast_tournament_with_agent(None, None, client, "minibench", None, limit=2)
    assert [q.id_of_post for q in live.await_args.args[0]] == [2, 3]
    await asyncio.sleep(0)
