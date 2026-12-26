"""The smooth curve of the agent's number questions: its shape, the site's rules, the ways back."""

from __future__ import annotations

import logging
import random
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
from forecasting_tools import DiscreteQuestion, NumericDistribution, NumericQuestion, Percentile

from nebula_forecaster import smooth_curve
from nebula_forecaster.agent_forecaster import AgentForecaster, agent_config
from nebula_forecaster.aggregation import aggregate_numeric_cdfs, clamp_percentiles_to_question
from nebula_forecaster.bot import NebulaForecaster
from nebula_forecaster.config import build_config
from nebula_forecaster.smooth_curve import MIN_OUTSIDE, ReadyCurve, ready_mix, smooth_distribution

HEIGHTS = (0.1, 0.2, 0.4, 0.6, 0.8, 0.9)


def number_question(
    low=4000.0, high=8000.0, open_low=True, open_high=True, steps=200, zero_point=None
) -> NumericQuestion:
    kind = NumericQuestion if steps == 200 else DiscreteQuestion
    half = (high - low) / steps / 2 if steps != 200 else 0.0
    return kind(
        question_text="How much?",
        background_info="",
        resolution_criteria="",
        fine_print="",
        unit_of_measure="points",
        lower_bound=low,
        upper_bound=high,
        open_lower_bound=open_low,
        open_upper_bound=open_high,
        nominal_lower_bound=low + half,
        nominal_upper_bound=high - half,
        zero_point=zero_point,
        cdf_size=steps + 1,
        page_url="https://www.metaculus.com/questions/99903/",
        id_of_post=99903,
        id_of_question=99903,
        close_time=datetime.now(UTC) + timedelta(hours=2),
    )


def points(values, question) -> list[Percentile]:
    declared = [Percentile(percentile=p, value=float(v)) for p, v in zip(HEIGHTS, values)]
    return clamp_percentiles_to_question(declared, question)


def shares_of(prediction: NumericDistribution) -> np.ndarray:
    return np.array([p.percentile for p in prediction.get_cdf()])


def share_below(prediction: NumericDistribution, value: float) -> float:
    curve = prediction.get_cdf()
    return float(np.interp(value, [p.value for p in curve], [p.percentile for p in curve]))


def assert_the_site_takes_it(prediction: NumericDistribution, question: NumericQuestion) -> None:
    shares, steps = shares_of(prediction), question.cdf_size - 1
    assert len(shares) == question.cdf_size
    assert np.diff(shares).min() >= max(0.01 / steps, 5e-5)
    assert np.diff(shares).max() <= 0.2 * 200 / steps
    assert shares[0] >= 0.001 if question.open_lower_bound else shares[0] == 0.0
    assert shares[-1] <= 0.999 if question.open_upper_bound else shares[-1] == 1.0


CASES = {
    "usual": (dict(), (5400, 5600, 5850, 6050, 6300, 6500)),
    "301 values": (dict(low=1.745, high=4.755, steps=301), (3.36, 3.41, 3.47, 3.52, 3.59, 3.66)),
    "11 values": (dict(low=-0.5, high=10.5, open_low=False, open_high=False, steps=11), (0, 1, 2, 3, 5, 7)),
    "zero is likely": (dict(low=0, high=40, open_low=False), (0, 1, 3, 6, 11, 16)),
    "near the top": (dict(low=0, high=100, open_low=False, open_high=False), (85, 91, 96, 98, 99, 99.5)),
    "log scale": (dict(low=1, high=1e6, zero_point=0.0), (900, 1500, 3000, 5000, 9000, 20000)),
    "a spike": (dict(low=10, high=50), (18.205, 18.213, 18.22, 18.227, 18.245, 18.9)),
    "mostly above the range": (dict(low=50, high=150), (134, 142.5, 153, 161.5, 173.5, 184)),
}


@pytest.mark.parametrize("name", CASES)
def test_run_and_mix_keep_the_rules_of_the_site(name) -> None:
    settings, values = CASES[name]
    question = number_question(**settings)
    run = smooth_distribution(points(values, question), question)
    assert type(run) is ReadyCurve
    mix = ready_mix(aggregate_numeric_cdfs([run, run, run], question))
    assert type(mix) is ReadyCurve
    assert_the_site_takes_it(mix, question)


def test_random_answers_never_break_the_rules() -> None:
    rnd = random.Random(7)
    for _ in range(150):
        steps = rnd.choice([5, 11, 46, 101, 200, 200, 301])
        low, width = rnd.choice([0.0, -50.0, 4000.0]), rnd.choice([1.0, 40.0, 300.0, 1e6])
        question = number_question(low, low + width, rnd.random() < 0.5, rnd.random() < 0.5, steps)
        centre, spread = low + width * rnd.uniform(0.0, 1.0), width * 10 ** rnd.uniform(-4, -0.5)
        values = sorted(centre + spread * rnd.gauss(0, 1) for _ in HEIGHTS)
        run = smooth_distribution(points(values, question), question)
        assert_the_site_takes_it(ready_mix(aggregate_numeric_cdfs([run], question)), question)


def test_the_curve_goes_through_the_runs_own_percentiles() -> None:
    question = number_question()
    values = (5400, 5600, 5850, 6050, 6300, 6500)
    run = smooth_distribution(points(values, question), question)
    for height, value in zip(HEIGHTS, values):
        assert share_below(run, value) == pytest.approx(height, abs=0.02)


def test_tails_are_thinner_than_straight_lines_but_two_percent_stay_outside() -> None:
    question = number_question()
    declared = points((5900, 5940, 5985, 6015, 6060, 6100), question)
    run = smooth_distribution(declared, question)
    lines = NumericDistribution.from_question(declared, question, standardize_cdf=True)
    band = lambda p: share_below(p, 6200) - share_below(p, 5800)  # noqa: E731
    assert band(run) > band(lines) + 0.05
    # Outside each open end the site gets about two percent; the library's lines give five.
    assert shares_of(run)[0] == pytest.approx(MIN_OUTSIDE, abs=0.003)
    assert 1 - shares_of(run)[-1] == pytest.approx(MIN_OUTSIDE, abs=0.003)
    assert shares_of(lines)[0] == pytest.approx(0.05, abs=0.003)


def test_what_a_run_puts_outside_the_range_stays_there() -> None:
    question = number_question(low=50, high=150)
    run = smooth_distribution(points((134, 142.5, 153, 161.5, 173.5, 184), question), question)
    assert 1 - shares_of(run)[-1] == pytest.approx(0.63, abs=0.04)


def test_a_result_at_a_closed_end_keeps_its_share_in_the_mix() -> None:
    question = number_question(low=0, high=40, open_low=False)
    run = smooth_distribution(points((0, 1, 3, 6, 11, 16), question), question)
    mix = aggregate_numeric_cdfs([run, run, run], question)
    first_of_run = np.diff(shares_of(run))[0]
    assert first_of_run > 0.10  # the run says: 10% at 0
    assert np.diff(shares_of(mix))[0] < 0.6 * first_of_run  # the library's second pass halves it
    assert np.diff(shares_of(ready_mix(mix)))[0] > 0.95 * first_of_run


@pytest.mark.parametrize("broken", [RuntimeError("no"), None])
def test_straight_lines_are_the_way_back_for_a_run(broken, caplog) -> None:
    question = number_question()
    declared = points((5400, 5600, 5850, 6050, 6300, 6500), question)
    curve = {"side_effect": broken} if broken else {"return_value": np.full(201, np.nan)}
    with caplog.at_level(logging.WARNING), patch.object(smooth_curve, "smooth_shares", **curve):
        run = smooth_distribution(declared, question)
    assert type(run) is NumericDistribution and "straight lines used" in caplog.text
    lines = NumericDistribution.from_question(declared, question, standardize_cdf=True)
    assert shares_of(run) == pytest.approx(shares_of(lines))


def test_all_outside_the_range_goes_back_to_straight_lines() -> None:
    question = number_question(low=0, high=100)
    run = smooth_distribution(points((100.5, 100.6, 100.7, 100.8, 100.9, 101), question), question)
    assert type(run) is NumericDistribution
    assert_the_site_takes_it(ready_mix(aggregate_numeric_cdfs([run], question)), question)


def test_the_librarys_path_is_the_way_back_for_the_mix(caplog) -> None:
    question = number_question()
    run = smooth_distribution(points((5400, 5600, 5850, 6050, 6300, 6500), question), question)
    mix = aggregate_numeric_cdfs([run], question)
    with caplog.at_level(logging.WARNING), patch.object(smooth_curve, "ready_curve", side_effect=ValueError("no")):
        assert ready_mix(mix) is mix
    assert "library's own path" in caplog.text
    six = NumericDistribution.from_question(points((5400, 5600, 5850, 6050, 6300, 6500), question), question)
    assert ready_mix(six) is six  # six points are no finished curve


# ---------------------------------------------------------------- inside the bot


def answer(*values) -> str:
    return "Reasoning.\n" + "\n".join(f"Percentile {round(100 * p)}: {v}" for p, v in zip(HEIGHTS, values))


def bot_with(tmp_path, text: str) -> AgentForecaster:
    config = agent_config(build_config("micro", min_balance_usd=0.0), tmp_path / "captures.jsonl")

    class Fake:
        def __init__(self, slot) -> None:
            self.slot = slot
            self.invoke = AsyncMock(return_value=text)

    return AgentForecaster(config, llm_factory=Fake)


@pytest.mark.asyncio
async def test_the_site_gets_the_smooth_mix(tmp_path) -> None:
    question = number_question()
    bot = bot_with(tmp_path, answer(5900, 5940, 5985, 6015, 6060, 6100))
    report = await bot.forecast_question(question)
    assert bot.answers_read == {"pattern": 3, "parser": 0, "unreadable": 0}
    assert type(report.prediction) is ReadyCurve
    assert_the_site_takes_it(report.prediction, question)
    assert shares_of(report.prediction)[0] < 0.03
    site = MagicMock()
    await report.publish_report_to_metaculus(metaculus_client=site)
    question_id, posted = site.post_numeric_question_prediction.call_args.args
    assert question_id == 99903 and posted == shares_of(report.prediction).tolist()
    assert "chance of value below" in report.explanation


@pytest.mark.asyncio
async def test_an_answer_read_by_the_usual_parse_path_is_smooth_too(tmp_path) -> None:
    question = number_question(low=0, high=40, open_low=False)
    bot = bot_with(tmp_path, answer(0, 0, 3, 6, 11, 16))  # two equal values: not the exact pattern
    down = AsyncMock(side_effect=RuntimeError("parser down"))
    with patch("nebula_forecaster.bot.structure_output", down):
        report = await bot.forecast_question(question)
    assert bot.answers_read == {"pattern": 0, "parser": 3, "unreadable": 0}
    assert type(report.prediction) is ReadyCurve
    assert np.diff(shares_of(report.prediction))[0] > 0.10


@pytest.mark.asyncio
async def test_the_other_profiles_keep_the_librarys_lines(tmp_path) -> None:
    config = build_config("micro", min_balance_usd=0.0)
    config = replace(config, captures_path=str(tmp_path / "captures.jsonl"))
    bot = NebulaForecaster(
        config, publish_reports_to_metaculus=False, skip_previously_forecasted_questions=False
    )
    for llm in bot._slot_llms.values():
        llm.invoke = AsyncMock(return_value=answer(5900, 5940, 5985, 6015, 6060, 6100))
    down = AsyncMock(side_effect=RuntimeError("down"))
    with (
        patch("nebula_forecaster.bot.structure_output", down),
        patch("nebula_forecaster.bot.run_research_pipeline", AsyncMock(return_value="brief")),
    ):
        report = await bot.forecast_question(number_question())
    assert type(report.prediction) is NumericDistribution
    assert shares_of(report.prediction)[0] == pytest.approx(0.05, abs=0.005)
