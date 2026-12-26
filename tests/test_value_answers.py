"""A probability per value for numbers with only a few possible values: names, shares, ways back."""

from __future__ import annotations

import random
from dataclasses import replace
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
from forecasting_tools import NumericQuestion
from test_smooth_curve import answer, assert_the_site_takes_it, bot_with, number_question, shares_of

from nebula_forecaster.aggregation import RawOption, RawOptionList, aggregate_numeric_cdfs
from nebula_forecaster.bot import NebulaForecaster
from nebula_forecaster.config import build_config
from nebula_forecaster.smooth_curve import ReadyCurve, ready_mix
from nebula_forecaster.value_answers import (
    MAX_VALUES,
    outcome_names,
    parsed_shares,
    value_distribution,
)


def few(values: int, low=0.0, step=1.0, open_low=False, open_high=False) -> NumericQuestion:
    """A question whose answer is one of `values` numbers from `low` on."""
    edge = low - step / 2
    return number_question(edge, edge + values * step, open_low, open_high, values)


def listed(shares, names) -> str:
    return "Reasoning.\n" + "\n".join(f"{name}: {share}%" for name, share in zip(names, shares))


def parsed(names, numbers) -> RawOptionList:
    """What the parser model gives back."""
    return RawOptionList(
        predicted_options=[RawOption(option_name=n, probability=p) for n, p in zip(names, numbers)]
    )


def parser_model(**answer) -> patch:
    return patch("nebula_forecaster.agent_forecaster.structure_output", AsyncMock(**answer))


# ---------------------------------------------------------------- the names


def test_every_outcome_has_a_name() -> None:
    assert outcome_names(few(3)) == ["Value 0", "Value 1", "Value 2"]
    assert outcome_names(few(3, low=28, open_low=True, open_high=True)) == [
        "Below 28", "Value 28", "Value 29", "Value 30", "Above 30",
    ]  # fmt: skip
    assert outcome_names(few(4, step=0.5, open_high=True)) == [
        "Value 0", "Value 0.5", "Value 1", "Value 1.5", "Above 1.5",
    ]  # fmt: skip
    assert outcome_names(few(3, low=-1)) == ["Value -1", "Value 0", "Value 1"]
    assert outcome_names(few(3, low=5000, step=1000)) == ["Value 5000", "Value 6000", "Value 7000"]


def test_metaculus_rounding_noise_does_not_matter() -> None:
    question = few(4, step=0.1)
    question.nominal_lower_bound = -8.7e-19
    assert outcome_names(question) == ["Value 0", "Value 0.1", "Value 0.2", "Value 0.3"]


def test_other_numbers_are_asked_as_percentiles() -> None:
    assert len(outcome_names(few(MAX_VALUES))) == MAX_VALUES
    assert outcome_names(few(MAX_VALUES + 1)) == []
    assert outcome_names(number_question()) == []  # a continuous range
    assert outcome_names(number_question(1, 1e6, steps=20, zero_point=0.0)) == []  # a log scale
    unknown = few(5)
    unknown.nominal_upper_bound = None
    assert outcome_names(unknown) == []
    shifted = few(5)  # the values would not lie in the middle of their steps
    shifted.nominal_lower_bound, shifted.nominal_upper_bound = 0.5, 4.5
    assert outcome_names(shifted) == []


# ---------------------------------------------------------------- the forecast


def test_every_value_gets_the_share_the_run_gave_it() -> None:
    question = few(5)
    given = dict(zip(outcome_names(question), (2, 53, 40, 4, 1)))
    run = value_distribution(given, question)
    assert type(run) is ReadyCurve
    assert np.diff(shares_of(run)) == pytest.approx([0.02, 0.53, 0.40, 0.04, 0.01], abs=0.005)
    mix = ready_mix(aggregate_numeric_cdfs([run, run, run], question))
    assert_the_site_takes_it(mix, question)
    assert np.diff(shares_of(mix)) == pytest.approx([0.02, 0.53, 0.40, 0.04, 0.01], abs=0.015)


def test_the_open_ends_get_their_shares_and_never_nothing() -> None:
    question = few(3, low=28, open_low=True, open_high=True)
    names = outcome_names(question)
    shares = shares_of(value_distribution(dict(zip(names, (10, 20, 30, 25, 15))), question))
    assert shares == pytest.approx([0.10, 0.30, 0.60, 0.85], abs=0.005)
    shares = shares_of(value_distribution(dict(zip(names, (0, 20, 60, 20, 0))), question))
    assert 0.005 < shares[0] < 0.007 and 0.005 < 1 - shares[-1] < 0.007


def test_random_lists_never_break_the_rules_of_the_site() -> None:
    rnd = random.Random(11)
    for _ in range(150):
        question = few(
            rnd.randint(2, MAX_VALUES), rnd.choice([-3, 0, 28]), rnd.choice([0.1, 0.5, 1, 1000]),
            rnd.random() < 0.5, rnd.random() < 0.5,
        )  # fmt: skip
        names = outcome_names(question)
        weights = [rnd.choice([0, 0, 1, 10, 90]) * rnd.random() for _ in names]
        weights[rnd.randrange(len(names))] += 1
        run = value_distribution(dict(zip(names, weights)), question)
        assert_the_site_takes_it(ready_mix(aggregate_numeric_cdfs([run], question)), question)


@pytest.mark.parametrize("shares", [(0, 0, 0), (50, -1, 51), (50, float("nan"), 50)])
def test_a_list_without_sense_is_refused(shares) -> None:
    question = few(3)
    with pytest.raises(ValueError):
        value_distribution(dict(zip(outcome_names(question), shares)), question)


# ---------------------------------------------------------------- a loose answer, read by the parser model

SIX_TO_EIGHT = ["Below 6", "Value 6", "Value 7", "Value 8", "Above 8"]
LOOSE = "| <6 | 1% |\n| 6 | 80% |\n| 7 | 12% |\n| 8 | 6.5% |\n| >8 | 0.5% |"


@pytest.mark.parametrize("numbers", [(1, 80, 12, 6.5, 0.5), (0.01, 0.8, 0.12, 0.065, 0.005)])
def test_the_parsers_list_may_be_in_percent_or_in_shares(numbers) -> None:
    assert outcome_names(few(3, low=6, open_low=True, open_high=True)) == SIX_TO_EIGHT
    shares = parsed_shares(parsed(SIX_TO_EIGHT, numbers), SIX_TO_EIGHT, LOOSE)
    assert list(shares) == SIX_TO_EIGHT
    assert list(shares.values()) == pytest.approx([0.01, 0.80, 0.12, 0.065, 0.005])


@pytest.mark.parametrize(
    "names",
    [
        ["Below 6", "6", "Value 7", "Value 8", "Above 8"],  # a bare 6 is no nearer to Value 6 than to Below 6
        ["<6", "6", "7", "8", ">8"],
        ["Below 6", "6 cases", "7 cases", "8 cases", "Above 8"],
        ["Below 6", "Value 6", "Value 6", "Value 8", "Above 8"],
        ["Below 6", "Value 6", "Value 7", "Value 8"],
        [*SIX_TO_EIGHT, "Value 9"],
    ],
)
def test_a_name_is_never_guessed(names) -> None:
    with pytest.raises(ValueError, match="not the outcomes"):
        parsed_shares(parsed(names, (1, 80, 12, 6.5, 0.5, 0)), SIX_TO_EIGHT, LOOSE)


@pytest.mark.parametrize(
    "numbers",
    [
        (20, 20, 20, 20, 20),  # the run wrote no such number
        (0, 0, 0, 0, 0),
        (1, 12, 12, 6.5, 0.5),  # adds up to 32%
        (1, 80, 80, 6.5, 0.5),
        (-1, 80, 12, 6.5, 0.5),
        (1, 80, float("nan"), 6.5, 0.5),
    ],
)
def test_a_list_that_the_run_did_not_write_is_refused(numbers) -> None:
    with pytest.raises(ValueError):
        parsed_shares(parsed(SIX_TO_EIGHT, numbers), SIX_TO_EIGHT, LOOSE)


# ---------------------------------------------------------------- inside the bot


@pytest.mark.asyncio
async def test_the_run_is_asked_for_every_value_and_the_site_gets_them(tmp_path) -> None:
    question = few(4, open_high=True)
    names = ["Value 0", "Value 1", "Value 2", "Value 3", "Above 3"]
    bot = bot_with(tmp_path, listed((30, 45, 15, 6, 6), names))  # 102%: still an exact list
    report = await bot.forecast_question(question)
    assert bot.answers_read == {"pattern": 3, "parser": 0, "unreadable": 0}
    for llm in bot._slot_llms.values():
        prompt = llm.invoke.await_args.args[0]
        assert prompt.rstrip().endswith("\n".join(f"{name}: XX%" for name in names))
        assert "one of the 5 outcomes" in prompt and "Percentile 10" not in prompt
        assert '"Value N" means' in prompt and '"Above N"' in prompt
    assert_the_site_takes_it(report.prediction, question)
    site = MagicMock()
    await report.publish_report_to_metaculus(metaculus_client=site)
    _, posted = site.post_numeric_question_prediction.call_args.args
    assert np.diff(posted) == pytest.approx([0.294, 0.441, 0.147, 0.059], abs=0.01)
    assert "chance of value below" in report.explanation


@pytest.mark.asyncio
async def test_a_typographic_minus_is_a_minus(tmp_path) -> None:
    question = few(3, low=-1)
    names = [name.replace("-", "\u2212") for name in outcome_names(question)]
    bot = bot_with(tmp_path, listed((20, 70, 10), names))
    report = await bot.forecast_question(question)
    assert bot.answers_read == {"pattern": 3, "parser": 0, "unreadable": 0}
    assert np.diff(shares_of(report.prediction)) == pytest.approx([0.20, 0.70, 0.10], abs=0.02)


@pytest.mark.asyncio
async def test_a_loose_list_goes_to_the_parser_model_without_a_second_run(tmp_path) -> None:
    question = few(3)
    bot = bot_with(tmp_path, "| 0 | 70% |\n| 1 | 29% |\n| 2 | 1% |")
    with parser_model(return_value=parsed(outcome_names(question), (0.7, 0.29, 0.01))) as parser:
        report = await bot.forecast_question(question)
    assert parser.await_args.kwargs["model"] is bot._parser_llm
    assert str(outcome_names(question)) in parser.await_args.kwargs["additional_instructions"]
    assert bot.answers_read == {"pattern": 0, "parser": 3, "unreadable": 0}
    assert all(llm.invoke.await_count == 1 for llm in bot._slot_llms.values())
    assert np.diff(shares_of(report.prediction)) == pytest.approx([0.70, 0.29, 0.01], abs=0.02)


@pytest.mark.asyncio
async def test_a_run_with_unclear_names_leaves_the_forecast_to_the_others(tmp_path) -> None:
    question = few(3, low=6, open_low=True, open_high=True)
    bot = bot_with(tmp_path, listed((1, 20, 60, 15, 4), outcome_names(question)))
    next(iter(bot._slot_llms.values())).invoke = AsyncMock(return_value="6: 95%, 7: 5%")
    with parser_model(return_value=parsed(["6", "7"], (95, 5))):
        report = await bot.forecast_question(question)
    assert bot.answers_read == {"pattern": 2, "parser": 0, "unreadable": 1}
    assert shares_of(report.prediction) == pytest.approx([0.01, 0.21, 0.81, 0.96], abs=0.02)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text, parser",
    [
        ("I cannot say.", {"side_effect": RuntimeError("down")}),
        ("I cannot say.", {"return_value": parsed(outcome_names(few(3)), (33.4, 33.3, 33.3))}),
        ("Value 0: 5%\nValue 1: 5%\nValue 2: 5%", {"return_value": parsed(outcome_names(few(3)), (5, 5, 5))}),
    ],
)
async def test_a_list_nobody_can_read_makes_no_forecast(tmp_path, text, parser) -> None:
    bot = bot_with(tmp_path, text)
    with parser_model(**parser), pytest.raises(Exception):  # noqa: B017 - the bot's own error
        await bot.forecast_question(few(3))
    assert bot.answers_read == {"pattern": 0, "parser": 0, "unreadable": 3}


@pytest.mark.asyncio
async def test_the_other_profiles_are_still_asked_for_percentiles(tmp_path) -> None:
    config = build_config("micro", min_balance_usd=0.0)
    config = replace(config, captures_path=str(tmp_path / "captures.jsonl"))
    bot = NebulaForecaster(
        config, publish_reports_to_metaculus=False, skip_previously_forecasted_questions=False
    )
    for llm in bot._slot_llms.values():
        llm.invoke = AsyncMock(return_value=answer(0, 0.5, 1, 1.5, 2, 3))
    with (
        patch("nebula_forecaster.bot.structure_output", AsyncMock(side_effect=RuntimeError("down"))),
        patch("nebula_forecaster.bot.run_research_pipeline", AsyncMock(return_value="brief")),
    ):
        await bot.forecast_question(few(5))
    prompt = next(iter(bot._slot_llms.values())).invoke.await_args.args[0]
    assert "Percentile 10" in prompt and "Value 0" not in prompt
