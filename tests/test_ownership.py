"""Two runners, one account: prove a question is never forecast or paid for twice."""

from __future__ import annotations

import asyncio
import json
import random
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from forecasting_tools import BinaryQuestion

import main
from nebula_forecaster import ownership
from nebula_forecaster.bot import BalanceFloorReached, NebulaForecaster, QuestionSkipped, find_skip
from nebula_forecaster.config import build_config
from nebula_forecaster.ownership import DEFAULT_WINDOWS as W
from nebula_forecaster.ownership import may_post, may_start, owner_now

HALF_MINUTES = [m / 2 for m in range(0, 2 * 600)]


async def _instant_research(**_: object) -> str:
    return "### Research\nNothing new."


@pytest.fixture(autouse=True)
def _no_research_or_parser_calls():
    """These tests are about who forecasts, not how: research and the parser are stubs."""
    with (
        patch("nebula_forecaster.bot.run_research_pipeline", _instant_research),
        patch("nebula_forecaster.bot.structure_output", AsyncMock(side_effect=RuntimeError("regex only"))),
    ):
        yield


def _question(age_min: float = 5.0, window_min: float = 180.0, post_id: int = 99801, slug: str | None = None):
    now = datetime.now(UTC)
    opened = now - timedelta(minutes=age_min)
    return BinaryQuestion(
        question_text="Will X happen before the end of December 2026?",
        background_info="",
        resolution_criteria="Resolves Yes if X happens.",
        fine_print="",
        page_url=f"https://www.metaculus.com/questions/{post_id}/",
        id_of_post=post_id,
        id_of_question=post_id,
        open_time=opened,
        close_time=opened + timedelta(minutes=window_min),
        tournament_slugs=[slug] if slug else [],
    )


def _bot(tmp_path, runner: str, name: str = "cap.jsonl", min_balance_usd: float = 0.0) -> NebulaForecaster:
    config = build_config(profile="eco", min_balance_usd=min_balance_usd, runner=runner)
    object.__setattr__(config, "captures_path", str(tmp_path / name))
    bot = NebulaForecaster(config=config, publish_reports_to_metaculus=False)
    for llm in bot._slot_llms.values():
        llm.invoke = AsyncMock(return_value="Probability: 40%")  # type: ignore[method-assign]
    return bot


# ---------------------------------------------------------------- the time split itself


def test_windows_never_overlap_on_regular_questions() -> None:
    for age in HALF_MINUTES:
        local_start, cloud_start = may_start("local", age), may_start("cloud", age)
        local_post, cloud_post = may_post("local", age), may_post("cloud", age)
        assert not (local_start and cloud_start), age
        # A runner may only publish inside its own slice, and the slices are disjoint.
        assert not (local_post and cloud_post), age
        assert (not local_start) or local_post, age
        assert (not cloud_start) or cloud_post, age


def test_windows_never_overlap_on_market_pulse() -> None:
    for to_close in HALF_MINUTES + [720.0, 1500.0]:
        args = (None, to_close, True)
        assert not (may_start("local", *args) and may_start("cloud", *args)), to_close
        assert not (may_post("local", *args) and may_post("cloud", *args)), to_close
        assert (not may_start("local", *args)) or may_post("local", *args), to_close
        assert (not may_start("cloud", *args)) or may_post("cloud", *args), to_close


def test_gaps_are_longer_than_the_slack_after_the_last_start() -> None:
    """A run that starts at the last allowed minute still cannot post into the other slice."""
    assert W.local_start_until < W.local_post_until < W.cloud_start_from
    assert W.cloud_start_until < W.cloud_post_until < W.local_rescue_from
    assert W.mp_local_start_above > W.mp_local_post_above > W.mp_cloud_start_at_most
    assert W.mp_cloud_start_above > W.mp_cloud_post_above > W.mp_local_rescue_at_most


def test_every_three_hour_question_has_an_owner_most_of_the_time() -> None:
    owned = [owner_now(age) for age in range(0, 179)]
    assert owned[5] == "local" and owned[100] == "cloud" and owned[160] == "local"
    assert owned.count("nobody") <= 35  # two short hand-over gaps
    assert owned.count("cloud") >= 60  # the cloud gets at least four 15-minute triggers


def test_unknown_open_time_has_exactly_one_owner_and_any_is_unrestricted() -> None:
    assert may_start("local", None) and not may_start("cloud", None)
    assert may_post("local", None) and not may_post("cloud", None)
    assert all(may_start("any", age) and may_post("any", age) for age in (None, 0.0, 35.0, 130.0))


def test_market_pulse_is_recognised_by_slug_or_url() -> None:
    assert ownership.is_market_pulse(_question(slug="market-pulse-26q4"))
    assert not ownership.is_market_pulse(_question(slug="fall-futureeval-2026"))
    assert ownership.is_market_pulse(SimpleNamespace(tournament_slugs=[], page_url="https://x/market-pulse-27q1/1"))


def test_runner_comes_from_argument_or_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    assert build_config(profile="eco").runner == "any"
    monkeypatch.setenv("NEBULA_RUNNER", "cloud")
    assert build_config(profile="eco").runner == "cloud"
    assert build_config(profile="eco", runner="local").runner == "local"
    with pytest.raises(ValueError):
        build_config(profile="eco", runner="laptop")
    assert main.parse_args(["--runner", "cloud"]).runner == "cloud"


# ---------------------------------------------------------------- the bot obeys the split


@pytest.mark.asyncio
async def test_cloud_leaves_a_young_question_to_the_local_machine(tmp_path) -> None:
    bot = _bot(tmp_path, "cloud")
    bot._forecast_already_posted = AsyncMock(return_value=False)  # type: ignore[method-assign]
    reports = await bot.forecast_questions([_question(age_min=5)], return_exceptions=True)
    assert reports == []
    assert "cloud runner's window" in bot.skipped[0][1]
    assert all(llm.invoke.await_count == 0 for llm in bot._slot_llms.values())  # nothing was paid


@pytest.mark.asyncio
async def test_local_leaves_a_mid_window_question_to_the_cloud_then_rescues_it(tmp_path) -> None:
    bot = _bot(tmp_path, "local")
    bot._forecast_already_posted = AsyncMock(return_value=False)  # type: ignore[method-assign]
    assert await bot.forecast_questions([_question(age_min=100)], return_exceptions=True) == []
    reports = await bot.forecast_questions([_question(age_min=160)], return_exceptions=True)
    assert len(reports) == 1 and not isinstance(reports[0], BaseException)


@pytest.mark.asyncio
async def test_live_check_stops_a_question_the_other_runner_already_forecast(tmp_path) -> None:
    """The list said "no forecast", Metaculus now says otherwise: skip before spending."""
    bot = _bot(tmp_path, "cloud")
    fresh = SimpleNamespace(already_forecasted=True)
    with patch.object(NebulaForecaster, "_fetch_live_question", return_value=fresh) as fetch:
        reports = await bot.forecast_questions([_question(age_min=100)], return_exceptions=True)
    assert reports == []
    fetch.assert_called_once_with(99801, 99801)
    assert "already on Metaculus" in bot.skipped[0][1]
    assert all(llm.invoke.await_count == 0 for llm in bot._slot_llms.values())


@pytest.mark.asyncio
async def test_live_check_failure_does_not_cost_the_question(tmp_path) -> None:
    bot = _bot(tmp_path, "cloud")
    with patch.object(NebulaForecaster, "_fetch_live_question", side_effect=OSError("offline")):
        reports = await bot.forecast_questions([_question(age_min=100)], return_exceptions=True)
    assert len(reports) == 1 and not isinstance(reports[0], BaseException)


@pytest.mark.asyncio
async def test_forecast_that_appears_mid_run_is_not_posted_over(tmp_path) -> None:
    bot = _bot(tmp_path, "cloud", name="cap_midrun.jsonl")
    # First check (before spending): nothing there. Second check (before posting): a forecast.
    bot._forecast_already_posted = AsyncMock(side_effect=[False, True])  # type: ignore[method-assign]
    reports = await bot.forecast_questions([_question(age_min=100)], return_exceptions=True)
    assert len(reports) == 1 and isinstance(reports[0], BaseException)
    assert isinstance(find_skip(reports[0]), QuestionSkipped)
    row = json.loads((tmp_path / "cap_midrun.jsonl").read_text().splitlines()[-1])
    assert row["published"] is False and "while this run worked" in row["not_posted_reason"]
    assert row["runner"] == "cloud"


@pytest.mark.asyncio
async def test_run_that_finishes_after_its_deadline_does_not_post(tmp_path, monkeypatch) -> None:
    bot = _bot(tmp_path, "cloud")
    bot._forecast_already_posted = AsyncMock(return_value=False)  # type: ignore[method-assign]
    question = _question(age_min=135)  # last minutes of the cloud start window
    real_now = datetime.now(UTC)

    async def slow_research(**_: object) -> str:
        # The run takes 25 minutes: the clock is now past the cloud post deadline (153).
        monkeypatch.setattr(ownership, "utc_now", lambda: real_now + timedelta(minutes=25))
        return "### Research\nNothing new."

    with patch("nebula_forecaster.bot.run_research_pipeline", slow_research):
        reports = await bot.forecast_questions([question], return_exceptions=True)
    assert isinstance(find_skip(reports[0]), QuestionSkipped)
    assert "post deadline" in bot.skipped[-1][1]


@pytest.mark.asyncio
async def test_unrestricted_runner_needs_no_network_for_dry_runs(tmp_path) -> None:
    bot = _bot(tmp_path, "any")
    with patch.object(NebulaForecaster, "_fetch_live_question", side_effect=AssertionError("no call")):
        reports = await bot.forecast_questions([_question(age_min=100)], return_exceptions=True)
    assert len(reports) == 1 and not isinstance(reports[0], BaseException)


# ---------------------------------------------------------------- simulation of both runners


async def _simulate(
    tmp_path, seed: int, local_online, cloud_every: int, max_run_min: int, live_check_works: bool = True
) -> list[tuple[str, int]]:
    """Run one 3-hour question minute by minute with both runners on a shared fake clock.

    Each runner starts a run on its trigger unless its previous run still works (the run
    lock on the Mac, the concurrency group in the cloud). Returns every (runner, minute)
    at which a forecast was published. Metaculus refuses forecasts after the close.
    With live_check_works=False the live "already forecast?" check is blind, so only the
    question list read at the start of a run and the time split protect the question.
    """
    rng = random.Random(seed)
    start = datetime.now(UTC)
    clock = {"minute": 0}
    posted: list[tuple[str, int]] = []
    busy = {"local": False, "cloud": False}
    tasks: list[asyncio.Task] = []

    def make_question() -> BinaryQuestion:
        q = BinaryQuestion(
            question_text="Will X happen?",
            background_info="",
            resolution_criteria="Yes if X.",
            fine_print="",
            page_url="https://www.metaculus.com/questions/99700/",
            id_of_post=99700,
            id_of_question=99700,
            open_time=start,
            close_time=start + timedelta(minutes=180),
        )
        q.already_forecasted = bool(posted)  # what the Metaculus list shows at this minute
        return q

    async def one_run(runner: str, run_id: int) -> None:
        bot = _bot(tmp_path, runner, name=f"sim_{seed}_{runner}_{run_id}.jsonl")
        duration = rng.randint(1, max_run_min)
        began = clock["minute"]

        async def live_check(_question_: object) -> bool:
            return bool(posted) and live_check_works

        async def research(**_: object) -> str:
            while clock["minute"] < began + duration:
                await asyncio.sleep(0)
            return "### Research\nNothing new."

        bot._forecast_already_posted = live_check  # type: ignore[method-assign]
        try:
            with patch("nebula_forecaster.bot.run_research_pipeline", research):
                reports = await bot.forecast_questions([make_question()], return_exceptions=True)
            if reports and not isinstance(reports[0], BaseException) and clock["minute"] < 180:
                posted.append((runner, clock["minute"]))  # this is where the real bot publishes
        finally:
            busy[runner] = False

    def trigger(runner: str, minute: int) -> None:
        if not busy[runner]:
            busy[runner] = True
            tasks.append(asyncio.create_task(one_run(runner, minute)))

    cloud_offset = rng.randint(0, cloud_every - 1) if cloud_every else 0
    local_offset = rng.randint(0, 9)
    with patch.object(ownership, "utc_now", lambda: start + timedelta(minutes=clock["minute"])):
        for minute in range(0, 260):
            clock["minute"] = minute
            if minute < 179:
                if local_online(minute) and minute % 10 == local_offset:
                    trigger("local", minute)
                if cloud_every and minute % cloud_every == cloud_offset:
                    trigger("cloud", minute)
            for _ in range(40):
                await asyncio.sleep(0)
        await asyncio.gather(*tasks)
    return posted


MAC_PATTERNS = {
    "online": lambda m: True,
    "offline": lambda m: False,
    "back_after_an_hour": lambda m: m >= 60,
    "drops_after_20_min": lambda m: m < 20,
    "flaky": lambda m: (m // 15) % 2 == 0,
}
RICH = {"effective_remaining": 100.0}


@pytest.mark.asyncio
@pytest.mark.parametrize("live_check_works", [True, False])
async def test_simulation_never_posts_twice_whatever_the_timing(tmp_path, live_check_works: bool) -> None:
    """Random run lengths (up to an hour) and trigger times; Mac online, flaky or offline.

    It must hold even with the live check blind: the time split alone is enough.
    """
    with patch("nebula_forecaster.bot.check_openrouter_balance", AsyncMock(return_value=RICH)):
        for seed in range(10):
            for name, online in MAC_PATTERNS.items():
                posted = await _simulate(
                    tmp_path, seed, online, cloud_every=15, max_run_min=60, live_check_works=live_check_works
                )
                assert len(posted) <= 1, (seed, name, posted)


@pytest.mark.asyncio
async def test_simulation_does_show_doubles_when_the_split_is_removed(tmp_path) -> None:
    """Check on the check: without the time split and the live check, doubles appear."""

    def always(*_: object, **__: object) -> bool:
        return True

    doubles = 0
    with (
        patch("nebula_forecaster.bot.check_openrouter_balance", AsyncMock(return_value=RICH)),
        patch("nebula_forecaster.bot.may_start", always),
        patch("nebula_forecaster.bot.may_post", always),
    ):
        for seed in range(10):
            posted = await _simulate(
                tmp_path, seed, MAC_PATTERNS["online"], cloud_every=15, max_run_min=60, live_check_works=False
            )
            doubles += len(posted) > 1
    assert doubles >= 3, doubles


@pytest.mark.asyncio
async def test_simulation_cloud_covers_an_offline_mac_and_mac_covers_a_dead_cloud(tmp_path) -> None:
    with patch("nebula_forecaster.bot.check_openrouter_balance", AsyncMock(return_value=RICH)):
        for seed in range(8):
            cloud_only = await _simulate(tmp_path, seed, lambda m: False, cloud_every=15, max_run_min=8)
            assert [r for r, _ in cloud_only] == ["cloud"], (seed, cloud_only)
            assert 78 <= cloud_only[0][1] < 153
            local_only = await _simulate(tmp_path, seed, lambda m: True, cloud_every=0, max_run_min=8)
            assert [r for r, _ in local_only] == ["local"], (seed, local_only)
            assert local_only[0][1] < 75
            late_mac = await _simulate(tmp_path, seed, lambda m: m >= 60, cloud_every=0, max_run_min=8)
            assert [r for r, _ in late_mac] == ["local"] and late_mac[0][1] >= 155, (seed, late_mac)


@pytest.mark.asyncio
async def test_claims_only_lists_the_question_and_never_forecasts(tmp_path) -> None:
    for runner, expected in (("local", [901]), ("cloud", [902])):
        bot = _bot(tmp_path, runner, f"claims-{runner}")
        bot.claims_only = True
        bot._forecast_already_posted = AsyncMock(return_value=False)
        young = _question(age_min=5, post_id=901)
        mid = _question(age_min=100, post_id=902)
        assert await bot.forecast_questions([young, mid], return_exceptions=True) == []
        assert bot.claimed == expected
        assert all(llm.invoke.await_count == 0 for llm in bot._slot_llms.values())


# ---------------------------------------------------------------- money floor with two runners


@pytest.mark.asyncio
async def test_floor_counts_questions_already_in_flight(tmp_path) -> None:
    """Three questions start at once: the balance reading does not show their cost yet."""
    bot = _bot(tmp_path, "any", min_balance_usd=15.5)
    with patch(
        "nebula_forecaster.bot.check_openrouter_balance",
        AsyncMock(return_value={"effective_remaining": 16.40}),
    ):
        questions = [_question(post_id=99811), _question(post_id=99812), _question(post_id=99813)]
        await bot._assert_above_floor(questions[0])  # 16.40 >= 15.90
        await bot._assert_above_floor(questions[1])  # 16.40 - 0.40 >= 15.90
        with pytest.raises(BalanceFloorReached, match="floor"):
            await bot._assert_above_floor(questions[2])  # 16.40 - 0.80 < 15.90


@pytest.mark.asyncio
async def test_floor_keeps_a_reserve_for_the_other_runner(tmp_path) -> None:
    bot = _bot(tmp_path, "cloud", min_balance_usd=15.5)
    with patch(
        "nebula_forecaster.bot.check_openrouter_balance",
        AsyncMock(return_value={"effective_remaining": 16.20}),
    ):
        with pytest.raises(BalanceFloorReached):
            await bot._assert_above_floor(_question(post_id=99821))  # 16.20 - 0.40 < 15.90
    solo = _bot(tmp_path, "any", min_balance_usd=15.5)
    with patch(
        "nebula_forecaster.bot.check_openrouter_balance",
        AsyncMock(return_value={"effective_remaining": 16.20}),
    ):
        await solo._assert_above_floor(_question(post_id=99822))  # alone on the key: allowed


@pytest.mark.asyncio
async def test_finished_question_frees_its_reserve_and_forces_a_fresh_balance(tmp_path) -> None:
    bot = _bot(tmp_path, "any", min_balance_usd=15.5)
    balance = AsyncMock(return_value={"effective_remaining": 20.0})
    with patch("nebula_forecaster.bot.check_openrouter_balance", balance):
        await bot.forecast_questions([_question(age_min=5)], return_exceptions=True)
        assert bot._inflight == set()
        calls = balance.await_count
        await bot._assert_above_floor(_question(post_id=99831))
        assert balance.await_count == calls + 1  # cache was dropped: the spend is counted


@pytest.mark.asyncio
async def test_floor_refusal_is_a_skip_not_a_failure(tmp_path) -> None:
    bot = _bot(tmp_path, "local", min_balance_usd=15.5)
    bot._forecast_already_posted = AsyncMock(return_value=False)  # type: ignore[method-assign]
    with patch(
        "nebula_forecaster.bot.check_openrouter_balance",
        AsyncMock(return_value={"effective_remaining": 15.60}),
    ):
        reports = await bot.forecast_questions([_question(age_min=5)], return_exceptions=True)
    done, skips, failures = main.split_outcomes(reports)
    assert (len(done), len(skips), len(failures)) == (0, 1, 0)
    assert isinstance(find_skip(reports[0]), BalanceFloorReached)
    assert all(llm.invoke.await_count == 0 for llm in bot._slot_llms.values())


def test_real_errors_still_count_as_failures() -> None:
    wrapped = RuntimeError("Error while processing question")
    wrapped.__cause__ = ExceptionGroup("Errors", [ValueError("model exploded")])
    assert find_skip(wrapped) is None
    done, skips, failures = main.split_outcomes([wrapped])
    assert (len(done), len(skips), len(failures)) == (0, 0, 1)


@pytest.mark.asyncio
async def test_start_below_floor_ends_cleanly_without_spending(monkeypatch, capsys) -> None:
    """Skip new spending with a visible warning; never crash, never exit non-zero."""
    monkeypatch.setenv("METACULUS_TOKEN", "test-token")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    args = main.parse_args(["--runner", "cloud", "--min-balance-usd", "15.5"])
    low = AsyncMock(return_value={"status": "ok", "effective_remaining": 15.10, "usage": 114.9})
    with (
        patch("main.cloud_armed_now", lambda: (True, "armed: test")),
        patch("main.check_openrouter_balance", low),
        patch("main.NebulaForecaster", side_effect=AssertionError("must not build the bot")),
    ):
        assert await main._run(args) == 0
    out = capsys.readouterr().out
    assert "::warning::Balance floor reached" in out
    assert "15.1" not in out  # the account balance never reaches a public run page


# ------------------------------------------- the moment that counts: spot score, not the close


def _times(spot_in_h: float | None, close_in_h: float = 72.0, reveal_in_h: float | None = None, opened_h_ago: float = 80.0):
    now = datetime.now(UTC)
    iso = lambda h: None if h is None else (now + timedelta(hours=h)).isoformat().replace("+00:00", "Z")  # noqa: E731
    return iso(-opened_h_ago), iso(close_in_h), iso(spot_in_h), iso(reveal_in_h)


def test_deadline_is_the_spot_scoring_time_when_it_comes_before_the_close() -> None:
    now = datetime.now(UTC)
    deadline = ownership.deadline_from_times(*_times(spot_in_h=5.0))
    assert deadline is not None and abs((deadline - now).total_seconds() - 5 * 3600) < 5
    # Never later than the close, even with a spot time set after it.
    late = ownership.deadline_from_times(*_times(spot_in_h=100.0))
    assert late is not None and abs((late - now).total_seconds() - 72 * 3600) < 5


def test_deadline_follows_the_metaculus_fallback_order() -> None:
    now = datetime.now(UTC)
    # No spot time: the community prediction reveal counts, when it is after the open.
    reveal = ownership.deadline_from_times(*_times(spot_in_h=None, reveal_in_h=6.0))
    assert reveal is not None and abs((reveal - now).total_seconds() - 6 * 3600) < 5
    # A reveal before the open is ignored, and with nothing else the close counts.
    opened, closes, _, _ = _times(spot_in_h=None)
    before_open = (now - timedelta(hours=200)).isoformat()
    for deadline in (
        ownership.deadline_from_times(opened, closes, None, before_open),
        ownership.deadline_from_times(opened, closes),
    ):
        assert deadline is not None and abs((deadline - now).total_seconds() - 72 * 3600) < 5
    assert ownership.deadline_from_times(None, None) is None
    assert ownership.deadline_from_times(opened, closes, "not a date") is not None


def _market_pulse_question(spot_in_h: float | None, close_in_h: float = 72.0, forecasted: bool = False):
    question = _question(age_min=80 * 60, window_min=(80 + close_in_h) * 60, slug="market-pulse-26q4")
    if spot_in_h is not None:
        spot = (datetime.now(UTC) + timedelta(hours=spot_in_h)).isoformat().replace("+00:00", "Z")
        question.api_json = {"question": {"spot_scoring_time": spot}}
    question.already_forecasted = forecasted
    return question


def test_market_pulse_window_follows_the_spot_time_not_the_close() -> None:
    """Real case of 18 Dec 2026: post 46010 closes 21 Dec but is scored 18 Dec 13:00 UTC."""
    half_day = 12 * 3600
    scored_today = _market_pulse_question(spot_in_h=5.0)  # closes in 3 days, scored in 5 h
    scored_at_close = _market_pulse_question(spot_in_h=None)  # closes in 3 days
    already_scored = _market_pulse_question(spot_in_h=-9.0)  # spot time passed, still open
    closing_soon = _market_pulse_question(spot_in_h=None, close_in_h=4.0)
    done = _market_pulse_question(spot_in_h=5.0, forecasted=True)
    due = main._filter_market_pulse_due(
        [scored_today, scored_at_close, already_scored, closing_soon, done], min_seconds=90, max_seconds=half_day
    )
    assert due == [scored_today, closing_soon]
    assert 299 < ownership.minutes_to_close(scored_today) < 301
    assert ownership.minutes_to_close(already_scored) < 0


async def test_bot_does_not_pay_for_a_question_whose_spot_score_was_already_taken(tmp_path) -> None:
    bot = _bot(tmp_path, "any")
    with patch.object(bot, "_assert_above_floor", new=AsyncMock()) as floor:
        with pytest.raises(QuestionSkipped, match="stops counting"):
            await bot.run_research(_market_pulse_question(spot_in_h=-9.0))
    floor.assert_not_awaited()
    for llm in bot._slot_llms.values():
        llm.invoke.assert_not_awaited()


def test_ordinary_three_hour_question_keeps_the_close_as_its_deadline() -> None:
    question = _question(age_min=5.0, window_min=180.0)
    question.api_json = {"question": {"spot_scoring_time": question.close_time.isoformat()}}
    assert 174 < ownership.minutes_to_close(question) < 176


# ------------------------------------------------- a new season is found on its first day


@pytest.mark.parametrize(
    ("slug", "name", "bots", "expected"),
    [
        ("spring-futureeval-2027", "Spring 2027 FutureEval Bot Tournament", "bots_only", True),
        ("spring-aib-2027", "Spring 2027 AI Benchmark", "bots_only", True),  # any name, as in 2024-2026
        ("market-pulse-27q1", "Market Pulse Challenge 27Q1", "include", True),
        ("minibench", "MiniBench", "", True),
        ("minibench-2027-01-05", "MiniBench Jan 5", "bots_only", True),
        ("metaculus-cup-spring-2027", "Metaculus Cup Spring 2027", "exclude_and_show", False),
        ("market-pulse-27q1", "Market Pulse Challenge 27Q1", "exclude_and_show", False),
        ("", "Animal Futures Tournament", "include", False),
        ("ACX2027", "ACX 2027 Prediction Contest", "exclude_and_show", False),
    ],
)
def test_bot_tournaments_are_recognised_whatever_the_season_is_called(slug, name, bots, expected) -> None:
    assert ownership.is_bot_prize_tournament(slug, name, bots) is expected


def test_discovery_adds_a_new_season_and_skips_ended_and_human_tournaments(monkeypatch) -> None:
    now = datetime.now(UTC)
    soon, past = (now + timedelta(days=90)).isoformat(), (now - timedelta(days=30)).isoformat()
    listing = [
        {"id": 1, "slug": "spring-aib-2027", "name": "Spring 2027 AI Benchmark", "bot_leaderboard_status": "bots_only", "forecasting_end_date": soon},
        {"id": 2, "slug": "market-pulse-27q1", "name": "Market Pulse Challenge 27Q1", "bot_leaderboard_status": "include", "forecasting_end_date": soon},
        {"id": 3, "slug": "summer-futureeval-2026", "name": "Summer 2026 FutureEval Bot Tournament", "bot_leaderboard_status": "bots_only", "forecasting_end_date": past},
        {"id": 4, "slug": "metaculus-cup-spring-2027", "name": "Metaculus Cup", "bot_leaderboard_status": "exclude_and_show", "forecasting_end_date": soon},
        {"id": 5, "slug": "", "name": "Animal Futures Tournament", "bot_leaderboard_status": "include", "forecasting_end_date": soon},
    ]
    monkeypatch.setenv("METACULUS_TOKEN", "test-token")
    monkeypatch.setattr(main.httpx, "get", lambda *a, **k: SimpleNamespace(status_code=200, json=lambda: listing))
    client = SimpleNamespace(
        CURRENT_AI_COMPETITION_ID=33121, CURRENT_MINIBENCH_ID="minibench", CURRENT_MARKET_PULSE_ID="market-pulse-26q4"
    )
    found = main._discover_active_tournaments(client)
    assert found == [33121, "minibench", "market-pulse-26q4", "spring-aib-2027", "market-pulse-27q1"]


def test_live_check_reads_the_right_question_inside_a_group_post(tmp_path) -> None:
    """Market Pulse posts are groups: the check used to fail on them (seen live on post 46010)."""
    bot = _bot(tmp_path, "cloud")
    still_open, done = _question(post_id=46010), _question(post_id=46010)
    still_open.id_of_question, still_open.already_forecasted = 46247, False
    done.id_of_question, done.already_forecasted = 47222, True
    calls: list[tuple] = []

    def fake_get(self, post_id, group_question_mode="exclude"):
        calls.append((post_id, group_question_mode))
        return [still_open, done]

    with patch("forecasting_tools.MetaculusClient.get_question_by_post_id", new=fake_get):
        assert bot._fetch_live_question(46010, 47222).already_forecasted is True
        assert bot._fetch_live_question(46010, 46247).already_forecasted is False
        assert bot._fetch_live_question(46010, 99999) is None
        assert bot._fetch_live_question(46010) is None
    assert calls[0] == (46010, "unpack_subquestions")

    def fake_single(self, post_id, group_question_mode="exclude"):
        return done

    with patch("forecasting_tools.MetaculusClient.get_question_by_post_id", new=fake_single):
        assert bot._fetch_live_question(47043, 47222) is done


def test_only_posts_unpacks_a_group_post_and_keeps_open_questions() -> None:
    single = SimpleNamespace(state="open", id_of_question=1)
    open_sub = SimpleNamespace(state=SimpleNamespace(value="open"), id_of_question=2)
    closed_sub = SimpleNamespace(state=SimpleNamespace(value="closed"), id_of_question=3)
    calls: list[tuple[int, str]] = []

    class FakeClient:
        def get_question_by_post_id(self, post_id: int, group_question_mode: str = "exclude"):
            calls.append((post_id, group_question_mode))
            return single if post_id == 10 else [open_sub, closed_sub]

    got = main.questions_for_posts(FakeClient(), [10, 20])  # type: ignore[arg-type]
    assert got == [single, open_sub]
    assert calls == [(10, "unpack_subquestions"), (20, "unpack_subquestions")]


# --------------------------------------------------------------------------- tournament switch


def _switch(text: str):
    from nebula_forecaster.tournament_switch import parse_switch

    return parse_switch(text)


SWITCH_TEXT = """
default = "off"

[[rule]]
match = ["fall-futureeval-2026"]
mode = "off"
why = "payout out of reach"

[[rule]]
match = "market-pulse-27q1"
mode = "on"

[[rule]]
match = "market-pulse-*"
mode = "off"

[[rule]]
match = "spring-*"
mode = "on"
"""


def test_switch_first_match_wins_and_covers_the_season_number_and_its_slug() -> None:
    switch = _switch(SWITCH_TEXT)
    assert switch.decide("fall-futureeval-2026") == ("off", "payout out of reach")
    assert switch.decide(33121)[0] == "off"  # the library names the same season by its number
    assert switch.is_on("market-pulse-27q1")
    assert not switch.is_on("market-pulse-26q4")
    assert switch.is_on("Spring-AIB-2027")
    assert switch.decide("minibench") == ("off", "no rule for this tournament: the default applies")


def test_switch_that_is_broken_or_missing_turns_everything_off(tmp_path) -> None:
    from nebula_forecaster.tournament_switch import load_switch

    for text in ('default = "on"\n[[rule]]\nmatch = "x"\nmode = "maybe"\n', 'default = "sometimes"\n', "default = [on\n"):
        switch = _switch(text)
        assert switch.problem
        assert not switch.is_on("spring-aib-2027")
    missing = load_switch(tmp_path / "nope.toml")
    assert missing.problem and not missing.is_on("minibench")
    good = tmp_path / "t.toml"
    good.write_text('default = "on"\n', encoding="utf-8")
    assert load_switch(good).is_on("anything")


def test_the_committed_switch_file_is_valid_and_reads_the_same_for_both_runners(monkeypatch) -> None:
    """The cloud runner and the Mac read this same file; a typo in it would stop the bot."""
    from nebula_forecaster.tournament_switch import SWITCH_FILE, load_switch

    monkeypatch.delenv("NEBULA_TOURNAMENT_SWITCH_FILE", raising=False)
    assert SWITCH_FILE.name == "tournaments.toml" and SWITCH_FILE.is_file()
    switch = load_switch()
    assert switch.problem == ""
    for rule in switch.rules:
        assert rule.why, f"rule {rule.patterns} needs a why"


def test_tournament_run_skips_what_is_switched_off_and_takes_a_new_market_pulse(monkeypatch, tmp_path) -> None:
    """Discovery of `market-pulse-27q1` to the bot, in one run, with the switch in between."""
    now = datetime.now(UTC)
    soon = (now + timedelta(days=90)).isoformat()
    listing = [
        {"id": 2, "slug": "market-pulse-27q1", "name": "Market Pulse Challenge 27Q1", "bot_leaderboard_status": "include", "forecasting_end_date": soon},
    ]
    monkeypatch.setenv("METACULUS_TOKEN", "test-token")
    monkeypatch.setattr(main.httpx, "get", lambda *a, **k: SimpleNamespace(status_code=200, json=lambda: listing))
    client = SimpleNamespace(
        CURRENT_AI_COMPETITION_ID=33121, CURRENT_MINIBENCH_ID="minibench", CURRENT_MARKET_PULSE_ID="market-pulse-26q4"
    )
    found = main._discover_active_tournaments(client)
    assert found == [33121, "minibench", "market-pulse-26q4", "market-pulse-27q1"]

    playing, paused = main.apply_tournament_switch(found, _switch(SWITCH_TEXT))
    assert playing == ["market-pulse-27q1"]
    assert [tid for tid, _ in paused] == [33121, "minibench", "market-pulse-26q4"]

    # The new quarter's group question, due in 8 hours, reaches the bot; one due in 3 days does not.
    due = _question(post_id=50001, window_min=8 * 60)
    later = _question(post_id=50002, window_min=3 * 24 * 60)
    asked: list = []
    client.get_all_open_questions_from_tournament = lambda tid: asked.append(tid) or [due, later]
    sent: list = []

    class FakeBot:
        async def forecast_questions(self, questions, return_exceptions=True):
            sent.extend(questions)
            return ["report"]

    config = SimpleNamespace(min_seconds_before_close=90, market_pulse_max_seconds_before_close=43200)
    out = asyncio.run(main._forecast_tournament(FakeBot(), client, playing[0], config))
    assert asked == ["market-pulse-27q1"] and out == ["report"]
    assert [q.id_of_post for q in sent] == [50001]

    # With everything off, nothing is listed and nothing can be spent.
    playing, paused = main.apply_tournament_switch(found, _switch('default = "off"\n'))
    assert playing == [] and len(paused) == 4


def test_no_request_to_a_source_site_names_the_owner() -> None:
    """The pages the bot reads must not be told who runs it (GitHub handle or repository)."""
    from pathlib import Path

    from nebula_forecaster import research

    assert "gus" not in research.SOURCE_USER_AGENT.lower()
    assert "github" not in research.SOURCE_USER_AGENT.lower()
    source = Path(research.__file__).read_text(encoding="utf-8").lower()
    assert "gus-dantas" not in source and "github.com/" not in source


def test_a_rule_can_name_a_cheaper_profile_and_a_cap_for_one_tournament() -> None:
    """`profile` and `max_questions` belong to one rule; the other tournaments keep the run's profile."""
    from typing import get_args

    from nebula_forecaster.config import BudgetProfile
    from nebula_forecaster.tournament_switch import PROFILES

    assert set(PROFILES) == set(get_args(BudgetProfile))
    text = (
        'default = "off"\n'
        '[[rule]]\nmatch = "minibench*"\nmode = "on"\nprofile = "micro"\nmax_questions = 74\nwhy = "measurement"\n'
        '[[rule]]\nmatch = "33121"\nmode = "on"\nwhy = "season"\n'
    )
    switch = _switch(text)
    assert switch.problem == ""
    rule = switch.rule_for("minibench")
    assert rule is not None and (rule.profile, rule.max_questions) == ("micro", 74)
    season = switch.rule_for("fall-futureeval-2026")
    assert season is not None and (season.profile, season.max_questions) == ("", 0)
    assert switch.rule_for("unknown-cup") is None

    # A profile that does not exist, or a cap that is not a whole number, must never spend.
    for bad in ('profile = "turbo"', "max_questions = -1", 'max_questions = "many"', "max_questions = true"):
        broken = _switch(f'[[rule]]\nmatch = "minibench"\nmode = "on"\n{bad}\n')
        assert broken.problem and not broken.is_on("minibench") and not broken.is_on(33121)


def test_the_cap_counts_what_the_bot_account_forecast_and_fails_closed(monkeypatch) -> None:
    """The count comes from Metaculus (both runners see the same); unreadable means no spending."""
    monkeypatch.setenv("METACULUS_TOKEN", "test-token")

    def forecast(yes: bool) -> dict:
        return {"my_forecasts": {"latest": {"start_time": 1} if yes else None}}

    pages = {
        0: {"results": [{"question": forecast(True)}, {"question": forecast(False)}], "next": "more"},
        100: {
            "results": [{"group_of_questions": {"questions": [forecast(True), forecast(True), forecast(False)]}}],
            "next": None,
        },
    }
    calls: list = []

    def fake_get(url, **kwargs):
        calls.append((url, kwargs.get("params")))
        if url.endswith("/users/me/"):
            return SimpleNamespace(status_code=200, json=lambda: {"id": 7})
        return SimpleNamespace(status_code=200, json=lambda: pages[kwargs["params"]["offset"]])

    assert main.count_forecast_questions("minibench", get=fake_get, pause=0) == 3
    assert calls[1][1]["forecaster_id"] == 7 and calls[1][1]["tournaments"] == "minibench"

    def limited(url, **kwargs):
        return SimpleNamespace(status_code=429, json=lambda: {})

    assert main.count_forecast_questions("minibench", get=limited, pause=0) is None
    monkeypatch.delenv("METACULUS_TOKEN")
    assert main.count_forecast_questions("minibench", get=fake_get, pause=0) is None


def test_a_capped_tournament_takes_only_new_questions_up_to_the_room_left() -> None:
    def question(post_id: int, done: bool):
        q = _question(post_id=post_id, window_min=8 * 60)
        q.already_forecasted = done
        return q

    listed = [question(1, True), question(2, False), question(3, False), question(4, False)]
    client = SimpleNamespace(get_all_open_questions_from_tournament=lambda tid: list(listed))
    sent: list = []

    class FakeBot:
        async def forecast_questions(self, questions, return_exceptions=True):
            sent.extend(q.id_of_post for q in questions)
            return ["report"] * len(questions)

        async def forecast_on_tournament(self, tid, return_exceptions=True):
            raise AssertionError("a capped tournament must not take the uncapped path")

    config = SimpleNamespace(min_seconds_before_close=90, market_pulse_max_seconds_before_close=43200)
    asyncio.run(main._forecast_tournament(FakeBot(), client, "minibench", config, limit=2))
    assert sent == [2, 3]
    sent.clear()
    asyncio.run(main._forecast_tournament(FakeBot(), client, "market-pulse-27q1", config, limit=1))
    assert sent == [2]
