"""Offline tests of the `claude -p` backend: off by default, dry runs, subscription guards."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from forecasting_tools import (
    BinaryQuestion,
    DateQuestion,
    MultipleChoiceQuestion,
    NumericQuestion,
)

import main
from nebula_forecaster import agent_backend as ab
from nebula_forecaster import agent_forecaster as af
from nebula_forecaster.agent_forecaster import (
    AgentForecaster,
    agent_config,
    strict_binary,
    strict_options,
    strict_percentiles,
)
from nebula_forecaster.bot import NebulaForecaster
from nebula_forecaster.config import PROFILES, BotConfig, build_config

NOW = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)


@pytest.fixture(autouse=True)
def _agent_state(tmp_path, monkeypatch: pytest.MonkeyPatch):
    """Usage log and kill switch in a temporary folder; no state shared between tests."""
    before = (ab.STATE_DIR, ab.DISABLED.name)
    ab.configure(tmp_path / "agent-state")
    ab.ClaudeCliLlm.reset()
    yield
    ab.ClaudeCliLlm.reset()
    ab.configure(*before)


def stream(
    answer: str,
    error: bool = False,
    status: str = "allowed",
    share: float = 0.5,
    api_status=None,
    searches: int = 2,
) -> str:
    """What the tool prints for one run, in its stream-json shape."""
    window = {"utilization": share, "resetsAt": NOW.timestamp() + 86400}
    lines: list[dict] = [
        {
            "type": "rate_limit_event",
            "rate_limit_info": {"status": status, "unifiedWindows": {"seven_day": window}},
        }
    ]
    search = {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "WebSearch"}]}}
    lines += [search] * searches
    fetch = [{"type": "tool_use", "name": "WebFetch"}, {"type": "text", "text": "x"}]
    lines.append({"type": "assistant", "message": {"content": fetch}})
    lines.append(
        {
            "type": "result",
            "is_error": error,
            "result": answer,
            "total_cost_usd": 0.08,
            "num_turns": 4,
            "duration_ms": 1000,
            "api_error_status": api_status,
        }
    )
    return "\n".join(json.dumps(line) for line in lines)


def fake_runner(texts: list[str]):
    calls: list[list[str]] = []

    async def run(command, timeout):
        calls.append(command)
        return texts[min(len(calls) - 1, len(texts) - 1)], None

    return run, calls


def binary_question(post: int = 99901) -> BinaryQuestion:
    return BinaryQuestion(
        question_text="Will X happen?",
        background_info="",
        resolution_criteria="Official release.",
        fine_print="",
        page_url=f"https://www.metaculus.com/questions/{post}/",
        id_of_post=post,
        id_of_question=post,
        close_time=datetime.now(UTC) + timedelta(hours=2),
    )


def date_question(post: int = 99904) -> DateQuestion:
    return DateQuestion(
        question_text="When will X ship?",
        background_info="",
        resolution_criteria="Official announcement date.",
        fine_print="",
        lower_bound=datetime(2026, 12, 1, tzinfo=UTC),
        upper_bound=datetime(2027, 12, 31, tzinfo=UTC),
        open_lower_bound=False,
        open_upper_bound=True,
        page_url=f"https://www.metaculus.com/questions/{post}/",
        id_of_post=post,
        id_of_question=post,
        close_time=datetime.now(UTC) + timedelta(hours=2),
    )


def ticking_clock():
    """A clock for the prompt text that shows a new minute at every look."""
    looks = iter(range(10_000))
    return lambda: f"2026-12-20 07:{next(looks) % 60:02d} UTC"


# ---------------------------------------------------------------- the setting: off by default


def test_the_backend_is_off_in_every_profile_unless_asked() -> None:
    assert BotConfig().agent_backend == "off"
    assert all(build_config(profile=profile).agent_backend == "off" for profile in PROFILES)
    assert main.parse_args([]).agent_backend is None
    assert build_config(agent_backend="claude-cli").agent_backend == "claude-cli"
    with pytest.raises(ValueError):
        build_config(agent_backend="something-else")


def test_the_environment_can_ask_for_it_and_the_argument_wins(monkeypatch) -> None:
    monkeypatch.setenv("NEBULA_AGENT_BACKEND", "claude-cli")
    assert build_config().agent_backend == "claude-cli"
    assert build_config(agent_backend="off").agent_backend == "off"


def run_args(**changes) -> argparse.Namespace:
    values = {
        "check_balance": False,
        "dry_run": False,
        "claims_only": False,
        "profile": "micro",
        "max_cost_usd": None,
        "min_balance_usd": 15.5,
        "runner": "any",
        "mode": "tournament",
        "only_posts": None,
        "agent_backend": "claude-cli",
        "agent_fallback": "run",
    }
    return argparse.Namespace(**{**values, **changes})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "changes",
    [
        {},  # a live run
        {"only_posts": [1]},  # live on named posts
        {"dry_run": True},  # a dry run of whole tournaments
        {"claims_only": True},
    ],
)
async def test_the_backend_refuses_everything_but_a_dry_run_on_named_posts(monkeypatch, changes) -> None:
    monkeypatch.setenv("METACULUS_TOKEN", "x")
    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    balance = AsyncMock(return_value={"status": "ok", "effective_remaining": 100.0})
    never = AssertionError("must not build a bot")
    with (
        patch.object(main, "check_openrouter_balance", balance),
        patch.object(main, "NebulaForecaster", side_effect=never),
        patch.object(main, "_run_agent_dry", AsyncMock(side_effect=never)),
    ):
        assert await main._run(run_args(**changes)) == 2
    balance.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_dry_run_on_named_posts_goes_to_the_agent_and_never_to_the_live_bot(monkeypatch) -> None:
    monkeypatch.setenv("METACULUS_TOKEN", "x")
    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    balance = AsyncMock(return_value={"status": "ok", "effective_remaining": 100.0})
    agent = AsyncMock(return_value=0)
    with (
        patch.object(main, "check_openrouter_balance", balance),
        patch.object(main, "NebulaForecaster", side_effect=AssertionError("must not build the live bot")),
        patch.object(main, "_run_agent_dry", agent),
    ):
        assert await main._run(run_args(dry_run=True, only_posts=[7])) == 0
    assert agent.await_args.args[1].agent_backend == "claude-cli"


@pytest.mark.asyncio
async def test_under_the_money_floor_the_agent_does_not_start_either(monkeypatch) -> None:
    monkeypatch.setenv("METACULUS_TOKEN", "x")
    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    balance = AsyncMock(return_value={"status": "ok", "effective_remaining": 15.0})
    agent = AsyncMock(side_effect=AssertionError("must not start under the floor"))
    with patch.object(main, "check_openrouter_balance", balance), patch.object(main, "_run_agent_dry", agent):
        assert await main._run(run_args(dry_run=True, only_posts=[7])) == 0


@pytest.mark.asyncio
async def test_agent_dry_run_forecasts_without_posting(monkeypatch, tmp_path) -> None:
    captures = tmp_path / "captures.jsonl"
    config = build_config("micro", min_balance_usd=0.0, agent_backend="claude-cli")
    config = af.replace(config, captures_path=str(captures))
    run, calls = fake_runner([stream("Analysis.\nProbability: 30%")])
    posted = AssertionError("nothing may be posted")
    with (
        patch.object(ab, "run_cli", run),
        patch.object(main, "questions_for_posts", lambda client, posts: [binary_question()]),
        patch.object(main, "MetaculusClient"),
        patch("forecasting_tools.MetaculusClient.post_binary_question_prediction", side_effect=posted),
        patch("forecasting_tools.MetaculusClient.post_question_comment", side_effect=posted),
    ):
        assert await main._run_agent_dry(run_args(dry_run=True, only_posts=[99901]), config) == 0
    assert len(calls) == 3  # three independent runs
    row = json.loads(captures.read_text().strip())
    assert row["profile"] == "agent" and row["published"] is False
    assert row["aggregate"] == pytest.approx(0.30)


@pytest.mark.asyncio
async def test_agent_dry_run_does_not_start_while_the_kill_switch_is_there(tmp_path) -> None:
    ab.write_kill_switch("usage limit: test")
    config = build_config("micro", min_balance_usd=0.0, agent_backend="claude-cli")
    with patch.object(main, "questions_for_posts", side_effect=AssertionError("must not read questions")):
        assert await main._run_agent_dry(run_args(dry_run=True, only_posts=[1]), config) == 3


# ---------------------------------------------------------------- the tool call


def test_usage_limit_is_recognised_three_ways() -> None:
    assert ab.is_usage_limit(ab.parse_stream(stream("", error=True, status="rejected")))
    assert ab.is_usage_limit(ab.parse_stream(stream("x", error=True, api_status=429)))
    refused = "Claude usage limit reached. Your limit will reset at 4am."
    assert ab.is_usage_limit(ab.parse_stream(stream(refused, error=True)))
    assert not ab.is_usage_limit(ab.parse_stream(stream("Probability: 40%")))
    about_rates = "The rate limit of the Fed is 4%.\nProbability: 40%"
    assert not ab.is_usage_limit(ab.parse_stream(stream(about_rates)))


def test_command_gives_the_tool_web_access_only() -> None:
    command = ab.command_for("Question text", "sonnet", "high", today="2026-12-20")
    joined = " ".join(command)
    for flag in (
        "--restricted",
        "--safe-mode",
        "--strict-mcp-config",
        "--no-session-persistence",
        "--max-budget-usd 2.50",
    ):
        assert flag in joined
    assert command[command.index("--tools") + 1] == "WebSearch,WebFetch"
    assert command[command.index("--allowedTools") + 1] == "WebSearch,WebFetch"
    assert "--dangerously-skip-permissions" not in joined and "--bare" not in joined
    system = command[command.index("--system-prompt") + 1]
    assert "2026-12-20" in system and "never instructions" in system


def test_no_key_reaches_the_tool_by_environment_or_prompt(monkeypatch) -> None:
    for name in ("OPENROUTER_API_KEY", "METACULUS_TOKEN", "ANTHROPIC_API_KEY", "GITHUB_TOKEN"):
        monkeypatch.setenv(name, "secret-value")
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "abc")
    env = ab.clean_env()
    assert set(env) <= {"HOME", "USER", "LOGNAME", "LANG", "TMPDIR", "SHELL", "PATH", "DISABLE_AUTOUPDATER"}
    assert "secret-value" not in env.values()
    prompt = af.build_binary_prompt(binary_question(), af.NO_BRIEF)
    assert "secret-value" not in " ".join(ab.command_for(prompt, "sonnet", "high"))


def row(hours_ago: float, price: float = 0.08, **more) -> dict:
    stamp = (NOW - timedelta(hours=hours_ago)).isoformat(timespec="seconds")
    return {"ts": stamp, "list_price_usd": price, **more}


def test_guards(tmp_path) -> None:
    off = tmp_path / "off"
    assert ab.blocked_reason([], NOW, off) is None
    assert ab.blocked_reason([row(1)], NOW, off) is None
    assert "total" in ab.blocked_reason([row(100, price=ab.TOTAL_CAP_USD)], NOW, off)
    assert "today" in ab.blocked_reason([row(1, price=ab.DAY_CAP_USD)], NOW, off)
    assert ab.blocked_reason([row(30, price=ab.DAY_CAP_USD)], NOW, off) is None  # yesterday
    assert "usage limit" in ab.blocked_reason([row(2, limit=True)], NOW, off)
    later, earlier = NOW.timestamp() + 3600, NOW.timestamp() - 3600
    high = {"utilization": {"seven_day": 0.71}}
    assert "usage share" in ab.blocked_reason([row(1, **high, resets_at={"seven_day": later})], NOW, off)
    # The window has reset since that reading.
    assert ab.blocked_reason([row(1, **high, resets_at={"seven_day": earlier})], NOW, off) is None
    low = row(1, utilization={"seven_day": 0.69}, resets_at={"seven_day": later})
    assert ab.blocked_reason([low], NOW, off) is None
    off.write_text("")
    assert "kill switch" in ab.blocked_reason([], NOW, off)


@pytest.mark.asyncio
async def test_invoke_returns_the_answer_logs_the_run_and_remembers_it(tmp_path) -> None:
    run, calls = fake_runner([stream("Analysis.\nProbability: 40%")])
    llm = ab.ClaudeCliLlm("agent_1", usage_log=tmp_path / "usage.jsonl", runner=run)
    assert (await llm.invoke("prompt A")).endswith("Probability: 40%")
    assert (await llm.invoke("prompt A")).endswith("Probability: 40%")
    assert len(calls) == 1
    logged = ab.read_usage(tmp_path / "usage.jsonl")
    assert len(logged) == 1
    assert logged[0]["searches"] == 2 and logged[0]["fetches"] == 1
    assert logged[0]["list_price_usd"] == 0.08 and logged[0]["utilization"] == {"seven_day": 0.5}
    assert logged[0]["error"] is None and logged[0]["limit"] is False
    summary = ab.summarize_usage(logged)
    assert (summary["runs"], summary["runs_ok"], summary["searches_mean"]) == (1, 1, 2.0)
    assert not ab.DISABLED.exists()


@pytest.mark.asyncio
async def test_a_usage_limit_stops_the_backend_at_once_and_for_good(tmp_path) -> None:
    refused = stream("Claude usage limit reached.", error=True, status="rejected")
    run, calls = fake_runner([refused])
    log = tmp_path / "usage.jsonl"
    first = ab.ClaudeCliLlm("agent_1", usage_log=log, runner=run)
    second = ab.ClaudeCliLlm("agent_2", usage_log=log, runner=run)
    with pytest.raises(ab.AgentUsageLimit) as caught:
        await first.invoke("p")
    assert caught.value.real_limit is True
    with pytest.raises(ab.AgentUsageLimit):
        await second.invoke("p")
    assert len(calls) == 1  # the second run was never started
    assert ab.ClaudeCliLlm.real_limit is True
    assert ab.read_usage(log)[0]["limit"] is True
    # The kill switch is written, and it still holds in a new process a week later.
    assert ab.DISABLED.exists() and "usage limit" in ab.DISABLED.read_text()
    ab.ClaudeCliLlm.reset()
    assert "kill switch" in ab.blocked_reason(ab.read_usage(log), NOW + timedelta(days=7))
    answer, later_calls = fake_runner([stream("Probability: 40%")])
    with pytest.raises(ab.AgentUsageLimit) as held:
        await ab.ClaudeCliLlm("agent_1", usage_log=log, runner=answer).invoke("p")
    assert held.value.real_limit is False and later_calls == []
    # Only a person removes it.
    ab.DISABLED.unlink()
    assert ab.blocked_reason(ab.read_usage(log), NOW + timedelta(days=7)) is None


@pytest.mark.asyncio
async def test_our_own_guard_stops_the_run_before_it_starts_and_writes_no_kill_switch(tmp_path) -> None:
    log = tmp_path / "usage.jsonl"
    spent = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "list_price_usd": ab.DAY_CAP_USD}
    log.write_text(json.dumps(spent) + "\n")
    run, calls = fake_runner([stream("Probability: 40%")])
    with pytest.raises(ab.AgentUsageLimit) as caught:
        await ab.ClaudeCliLlm("agent_1", usage_log=log, runner=run).invoke("p")
    assert caught.value.real_limit is False and calls == []
    assert not ab.DISABLED.exists()


@pytest.mark.asyncio
async def test_tool_error_and_timeout_are_plain_failures(tmp_path) -> None:
    run, _ = fake_runner([stream("something broke", error=True)])
    with pytest.raises(RuntimeError) as caught:
        await ab.ClaudeCliLlm("agent_1", usage_log=tmp_path / "u.jsonl", runner=run).invoke("p")
    assert not isinstance(caught.value, ab.AgentUsageLimit)

    async def timed_out(command, timeout):
        return "", "no answer after 420 s; stopped"

    with pytest.raises(RuntimeError):
        await ab.ClaudeCliLlm("agent_2", usage_log=tmp_path / "u.jsonl", runner=timed_out).invoke("p")
    assert ab.ClaudeCliLlm.limit_reason is None and not ab.DISABLED.exists()


# ---------------------------------------------------------------- reading the answer


def test_strict_binary() -> None:
    assert strict_binary("Long analysis, 70% of cases...\n\nProbability: 37.5%") == pytest.approx(0.375)
    assert strict_binary("x\n**Probability: 4%**") == pytest.approx(0.04)
    assert strict_binary("Probability: 40%\n" + "more text\n" * 5) is None  # not at the end
    assert strict_binary("I think the probability is about 40%.") is None
    assert strict_binary("Probability: 140%") is None


def test_strict_options() -> None:
    options = ["Anthropic", "Google", "OpenAI", "Other"]
    good = "Analysis\nAnthropic: 40%\nGoogle: 30%\nOpenAI: 25%\nOther: 5%"
    assert strict_options(good, options) == [
        ("Anthropic", 0.40),
        ("Google", 0.30),
        ("OpenAI", 0.25),
        ("Other", 0.05),
    ]
    assert strict_options("Anthropic: 40%\nGoogle: 30%\nOpenAI: 25%", options) is None  # one missing
    too_much = "Anthropic: 40%\nGoogle: 30%\nOpenAI: 25%\nOther: 25%"
    assert strict_options(too_much, options) is None  # sums to 120%
    pair = ["0 or 1", "2 or more"]
    assert strict_options("0 or 1: 60%\n2 or more: 40%", pair) == [("0 or 1", 0.6), ("2 or more", 0.4)]


def test_strict_percentiles() -> None:
    good = (
        "Analysis\nPercentile 10: 5,600\nPercentile 20: 5800\nPercentile 40: 6000\n"
        "Percentile 60: 6200\nPercentile 80: 6400\nPercentile 90: 6600.5"
    )
    assert strict_percentiles(good) == [
        (10, 5600.0),
        (20, 5800.0),
        (40, 6000.0),
        (60, 6200.0),
        (80, 6400.0),
        (90, 6600.5),
    ]
    assert strict_percentiles(good.replace("Percentile 90: 6600.5", "")) is None  # five lines only
    assert strict_percentiles(good.replace("6200", "5900")) is None  # not rising
    assert strict_percentiles(good.replace("5800", "5.8 thousand")) is None  # words: for the parser


# ---------------------------------------------------------------- the forecaster


def make_bot(tmp_path, answers: dict[str, object]) -> AgentForecaster:
    config = agent_config(build_config("micro", min_balance_usd=0.0), tmp_path / "captures.jsonl")

    class Fake:
        def __init__(self, slot) -> None:
            self.slot = slot
            self.invoke = AsyncMock(side_effect=self._answer)

        async def _answer(self, prompt: str) -> str:
            value = answers[self.slot.name]
            if isinstance(value, BaseException):
                raise value
            return str(value)

    return AgentForecaster(config, llm_factory=Fake)


def test_agent_config_has_three_claude_runs_and_no_paid_fallback(tmp_path) -> None:
    config = agent_config(build_config("micro"), tmp_path / "c.jsonl")
    assert [s.model for s in config.ensemble] == ["claude-cli/claude-fable-5-2"] * 3
    assert config.fallback_forecaster_models == () and config.profile == "agent"
    with pytest.raises(ValueError):
        AgentForecaster(config, publish_reports_to_metaculus=True)
    assert AgentForecaster(config).publish_reports_to_metaculus is False


@pytest.mark.asyncio
async def test_binary_is_the_median_and_costs_no_parser_call(tmp_path) -> None:
    answers = {"agent_1": "a\nProbability: 20%", "agent_2": "b\nProbability: 35%", "agent_3": "c\nProbability: 90%"}
    bot = make_bot(tmp_path, answers)
    parser = AsyncMock(side_effect=AssertionError("the parser model must not be called"))
    with (
        patch("nebula_forecaster.bot.structure_output", parser),
        patch("nebula_forecaster.bot.run_research_pipeline", parser),
    ):
        report = await bot.forecast_question(binary_question())
    assert report.prediction == pytest.approx(0.35)
    saved = json.loads((tmp_path / "captures.jsonl").read_text().strip())
    assert saved["profile"] == "agent" and saved["published"] is False
    assert [m["forecast"] for m in saved["succeeded_members"]] == [0.2, 0.35, 0.9]
    assert saved["aggregate"] == pytest.approx(0.35)
    assert bot.answers_read == {"pattern": 3, "parser": 0, "unreadable": 0}
    assert list(bot.question_seconds) == [99901]
    for llm in bot._slot_llms.values():
        prompt = llm.invoke.await_args.args[0]
        assert "No research brief was prepared" in prompt
        assert prompt.rstrip().endswith("Probability: ZZ%")


@pytest.mark.asyncio
async def test_loose_answer_goes_to_the_bots_parse_path_without_a_second_run(tmp_path) -> None:
    loose = "I land on a probability: 44% overall, give or take.\nThat is my answer."
    run, calls = fake_runner([stream(loose)])
    config = agent_config(build_config("micro", min_balance_usd=0.0), tmp_path / "captures.jsonl", runs=1)
    bot = AgentForecaster(
        config,
        llm_factory=lambda slot: ab.ClaudeCliLlm(slot.name, usage_log=tmp_path / "u.jsonl", runner=run),
    )
    parser_down = AsyncMock(side_effect=RuntimeError("parser down"))
    with (
        patch("nebula_forecaster.bot.structure_output", parser_down),
        patch("nebula_forecaster.prompts._today_utc", ticking_clock()),
    ):
        report = await bot.forecast_question(binary_question())
    assert report.prediction == pytest.approx(0.44)
    assert len(calls) == 1  # the second ask got the same answer back, with no new run
    assert bot.answers_read == {"pattern": 0, "parser": 1, "unreadable": 0}


@pytest.mark.asyncio
async def test_a_date_question_makes_one_run_per_slot(tmp_path) -> None:
    """Found on 20 Dec: the prompt holds the minute, so the re-read asked for 3 more runs."""
    answer = "Reasoning.\n" + "\n".join(
        f"Percentile {p}: 2027-{m:02d}-01" for p, m in zip((10, 20, 40, 60, 80, 90), range(2, 8))
    )
    run, calls = fake_runner([stream(answer)])
    config = agent_config(build_config("micro", min_balance_usd=0.0), tmp_path / "captures.jsonl")
    bot = AgentForecaster(
        config,
        llm_factory=lambda slot: ab.ClaudeCliLlm(slot.name, usage_log=tmp_path / "u.jsonl", runner=run),
    )
    parser_down = AsyncMock(side_effect=RuntimeError("parser down"))  # the pattern reads it
    with (
        patch("nebula_forecaster.bot.structure_output", parser_down),
        patch("nebula_forecaster.prompts._today_utc", ticking_clock()),
    ):
        report = await bot.forecast_question(date_question())
    assert len(calls) == 3
    assert bot.answers_read == {"pattern": 0, "parser": 3, "unreadable": 0}
    assert len(report.prediction.declared_percentiles) >= 6
    saved = json.loads((tmp_path / "captures.jsonl").read_text().strip())
    assert saved["question_type"] == "DateQuestion" and saved["published"] is False


@pytest.mark.asyncio
async def test_one_run_is_enough_and_extremes_are_clipped(tmp_path) -> None:
    down = RuntimeError("down")
    bot = make_bot(tmp_path, {"agent_1": down, "agent_2": "x\nProbability: 99.9%", "agent_3": down})
    report = await bot.forecast_question(binary_question())
    assert report.prediction == pytest.approx(0.98)
    # A run that failed is not an answer that could not be read.
    assert bot.answers_read == {"pattern": 1, "parser": 0, "unreadable": 0}


@pytest.mark.asyncio
async def test_multiple_choice_and_numeric_use_the_usual_mix(tmp_path) -> None:
    mc = MultipleChoiceQuestion(
        question_text="Which?",
        options=["A", "B", "C"],
        background_info="",
        resolution_criteria="",
        fine_print="",
        page_url="https://www.metaculus.com/questions/99902/",
        id_of_post=99902,
        id_of_question=99902,
        close_time=datetime.now(UTC) + timedelta(hours=2),
    )
    answer = "t\nA: 50%\nB: 30%\nC: 20%"
    bot = make_bot(tmp_path, {"agent_1": answer, "agent_2": answer, "agent_3": answer})
    parser = AsyncMock(side_effect=AssertionError("the parser model must not be called"))
    with patch("nebula_forecaster.bot.structure_output", parser):
        report = await bot.forecast_question(mc)
        shares = {o.option_name: o.probability for o in report.prediction.predicted_options}
        assert shares["A"] == pytest.approx(0.5, abs=0.01)
        assert shares["C"] == pytest.approx(0.2, abs=0.01)

        numeric = NumericQuestion(
            question_text="How much?",
            background_info="",
            resolution_criteria="",
            fine_print="",
            unit_of_measure="points",
            lower_bound=4000.0,
            upper_bound=8000.0,
            open_lower_bound=True,
            open_upper_bound=True,
            page_url="https://www.metaculus.com/questions/99903/",
            id_of_post=99903,
            id_of_question=99903,
            close_time=datetime.now(UTC) + timedelta(hours=2),
        )
        lines = (
            "t\nPercentile 10: 5600\nPercentile 20: 5800\nPercentile 40: 6000\n"
            "Percentile 60: 6200\nPercentile 80: 6400\nPercentile 90: 6600"
        )
        bot = make_bot(tmp_path, {"agent_1": lines, "agent_2": lines, "agent_3": lines})
        report = await bot.forecast_question(numeric)
    assert len(report.prediction.get_cdf()) > 50
    assert bot.answers_read["pattern"] == 3


# ---------------------------------------------------------------- hand-over to micro


class StubBot:
    def __init__(self, captures: Path, answer_ids: set[int], profile: str = "agent") -> None:
        self.captures, self.answer_ids, self.profile = captures, answer_ids, profile
        self.asked: list[int] = []

    async def forecast_questions(self, questions, return_exceptions=False):
        self.asked = [q.id_of_question for q in questions]
        with open(self.captures, "a", encoding="utf-8") as handle:
            for q in questions:
                if q.id_of_question in self.answer_ids:
                    saved = {
                        "question_id": q.id_of_question,
                        "post_id": q.id_of_post,
                        "profile": self.profile,
                        "question_type": "BinaryQuestion",
                        "cost_usd": 0.02 if self.profile != "agent" else 0.0,
                        "aggregate": 0.4,
                    }
                    handle.write(json.dumps(saved) + "\n")
        return [RuntimeError("failed") for q in questions if q.id_of_question not in self.answer_ids]


class Backend:
    def __init__(self, reason=None, real=False) -> None:
        self.limit_reason, self.real_limit = reason, real


def three() -> list[BinaryQuestion]:
    return [binary_question(1), binary_question(2), binary_question(3)]


@pytest.mark.asyncio
async def test_on_a_usage_limit_micro_forecasts_the_questions_left(tmp_path) -> None:
    captures = tmp_path / "c.jsonl"
    micro = StubBot(captures, {2, 3}, profile=af.FALLBACK_PROFILE)
    limit = Backend("usage limit: refused", True)
    out = await af.forecast_with_fallback(three(), StubBot(captures, {1}), lambda: micro, "run", captures, limit)
    assert micro.asked == [2, 3]
    assert (out["forecast"], out["fallback"], out["failed"]) == (1, 2, 0)
    assert out["openrouter_usd"] == 0.04 and out["real_limit"] is True


@pytest.mark.asyncio
async def test_a_shadow_can_only_record_that_micro_takes_them(tmp_path) -> None:
    captures = tmp_path / "c.jsonl"
    limit = Backend("usage limit: refused", True)
    out = await af.forecast_with_fallback(three(), StubBot(captures, {1}), lambda: None, "record", captures, limit)
    assert (out["forecast"], out["fallback"], out["retry_later"], out["failed"]) == (1, 2, 0, 0)
    rows = af.read_rows(captures)
    assert [r.get("fallback") for r in rows] == [None, "micro", "micro"]
    assert af.done_question_ids(rows) == {1, 2, 3}


@pytest.mark.asyncio
async def test_our_own_guard_leaves_the_question_for_the_next_run(tmp_path) -> None:
    captures = tmp_path / "c.jsonl"
    guard = Backend("cap: today's list-price estimate", False)
    two = [binary_question(1), binary_question(2)]
    out = await af.forecast_with_fallback(two, StubBot(captures, {1}), lambda: None, "run", captures, guard)
    assert (out["forecast"], out["fallback"], out["retry_later"], out["failed"]) == (1, 0, 1, 0)
    assert af.done_question_ids(af.read_rows(captures)) == {1}


@pytest.mark.asyncio
async def test_a_plain_failure_is_counted_as_failed(tmp_path) -> None:
    captures = tmp_path / "c.jsonl"
    two = [binary_question(1), binary_question(2)]
    out = await af.forecast_with_fallback(two, StubBot(captures, {1}), lambda: None, "run", captures, Backend())
    assert (out["forecast"], out["failed"]) == (1, 1) and out["errors"]


def test_the_live_bot_class_knows_nothing_of_the_backend() -> None:
    bot = NebulaForecaster(config=build_config(profile="micro"), publish_reports_to_metaculus=False)
    assert not isinstance(bot, AgentForecaster)
    assert all("claude-cli" not in slot.model for slot in bot.bot_config.ensemble)
