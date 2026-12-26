"""Offline unit and mocked integration tests for Nebula Forecaster."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, patch

import pytest
from forecasting_tools import (
    BinaryQuestion,
    DateQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    Percentile,
    PredictedOption,
    PredictedOptionList,
)

from nebula_forecaster.aggregation import (
    RawOption,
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
from nebula_forecaster.bot import NebulaForecaster
from nebula_forecaster.config import build_config
from nebula_forecaster.research import (
    compute_overlap_score,
    compute_random_walk_quantiles,
    extract_keywords,
    extract_resolution_urls,
)


def _make_binary_question(close_in_seconds: int = 7200) -> BinaryQuestion:
    now = datetime.now(UTC)
    return BinaryQuestion(
        question_text="Will the Federal Reserve cut rates at its December 2026 meeting?",
        background_info="See https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm for schedule.",
        resolution_criteria="Resolves Yes if the FOMC lowers the target range.",
        fine_print="Official Federal Reserve press release governs.",
        page_url="https://www.metaculus.com/questions/99901/",
        id_of_post=99901,
        id_of_question=99901,
        close_time=now + timedelta(seconds=close_in_seconds),
    )


def _make_mc_question() -> MultipleChoiceQuestion:
    now = datetime.now(UTC)
    return MultipleChoiceQuestion(
        question_text="Which lab will top the Arena Creative Writing leaderboard on Jan 1, 2027?",
        options=["Anthropic", "Google", "OpenAI", "Other"],
        background_info="",
        resolution_criteria="Official LMSYS Arena leaderboard.",
        fine_print="",
        page_url="https://www.metaculus.com/questions/99902/",
        id_of_post=99902,
        id_of_question=99902,
        close_time=now + timedelta(hours=2),
    )


def _make_numeric_question() -> NumericQuestion:
    now = datetime.now(UTC)
    return NumericQuestion(
        question_text="What will the S&P 500 closing price be on December 31, 2026?",
        background_info="",
        resolution_criteria="Yahoo Finance close for ^GSPC.",
        fine_print="",
        unit_of_measure="points",
        lower_bound=4000.0,
        upper_bound=8000.0,
        open_lower_bound=True,
        open_upper_bound=True,
        page_url="https://www.metaculus.com/questions/99903/",
        id_of_post=99903,
        id_of_question=99903,
        close_time=now + timedelta(hours=2),
    )


def _make_date_question() -> DateQuestion:
    now = datetime.now(UTC)
    return DateQuestion(
        question_text="When will the next major release ship?",
        background_info="",
        resolution_criteria="Official announcement date.",
        fine_print="",
        lower_bound=datetime(2026, 12, 1, tzinfo=UTC),
        upper_bound=datetime(2027, 12, 31, tzinfo=UTC),
        open_lower_bound=False,
        open_upper_bound=True,
        page_url="https://www.metaculus.com/questions/99904/",
        id_of_post=99904,
        id_of_question=99904,
        close_time=now + timedelta(hours=2),
    )


def test_aggregate_binary_clips_and_blends() -> None:
    p = aggregate_binary([0.20, 0.30, 0.40])
    assert 0.25 < p < 0.35

    extreme_high = aggregate_binary([0.999, 0.999, 0.999])
    assert extreme_high == pytest.approx(0.99)

    extreme_low = aggregate_binary([0.0001, 0.0001])
    assert extreme_low == pytest.approx(0.01)


def test_canonicalize_and_aggregate_multiple_choice() -> None:
    q = _make_mc_question()
    noisy_member_1 = PredictedOptionList(
        predicted_options=[
            PredictedOption(option_name="Option A: anthropic", probability=0.50),
            PredictedOption(option_name="Google", probability=0.35),
            PredictedOption(option_name="openai", probability=0.15),
            PredictedOption(option_name="Other", probability=0.0),
        ]
    )
    noisy_member_2 = PredictedOptionList(
        predicted_options=[
            PredictedOption(option_name="Anthropic", probability=0.40),
            PredictedOption(option_name="Google", probability=0.40),
            PredictedOption(option_name="OpenAI", probability=0.15),
            PredictedOption(option_name="Other", probability=0.05),
        ]
    )
    canon = canonicalize_option_list(noisy_member_1, q.options, prob_floor=0.01)
    assert [o.option_name for o in canon.predicted_options] == q.options
    assert sum(o.probability for o in canon.predicted_options) == pytest.approx(1.0)
    assert min(o.probability for o in canon.predicted_options) >= 0.009

    agg = aggregate_multiple_choice([noisy_member_1, noisy_member_2], q, weights=[1.0, 1.0])
    assert [o.option_name for o in agg.predicted_options] == q.options
    assert sum(o.probability for o in agg.predicted_options) == pytest.approx(1.0)
    probs = {o.option_name: o.probability for o in agg.predicted_options}
    assert probs["Anthropic"] > probs["Google"] > probs["OpenAI"] > probs["Other"] > 0.0


def test_aggregate_numeric_cdfs_preserves_uncertainty_and_monotonicity() -> None:
    q = _make_numeric_question()
    d1 = NumericDistribution.from_question(
        [
            Percentile(percentile=0.1, value=5600),
            Percentile(percentile=0.2, value=5750),
            Percentile(percentile=0.4, value=5900),
            Percentile(percentile=0.6, value=6050),
            Percentile(percentile=0.8, value=6200),
            Percentile(percentile=0.9, value=6350),
        ],
        q,
        standardize_cdf=True,
    )
    d2 = NumericDistribution.from_question(
        [
            Percentile(percentile=0.1, value=5900),
            Percentile(percentile=0.2, value=6050),
            Percentile(percentile=0.4, value=6200),
            Percentile(percentile=0.6, value=6350),
            Percentile(percentile=0.8, value=6500),
            Percentile(percentile=0.9, value=6700),
        ],
        q,
        standardize_cdf=True,
    )
    agg = aggregate_numeric_cdfs([d1, d2], q, tail_humility_weight=0.05)
    cdf = agg.get_cdf()
    vals = [pt.percentile for pt in cdf]
    assert all(vals[i] <= vals[i + 1] + 1e-9 for i in range(len(vals) - 1))
    assert 0.0 <= vals[0] <= 0.15
    assert 0.85 <= vals[-1] <= 1.0


def test_fallback_parsers() -> None:
    assert fallback_parse_binary("Reasoning...\nFinal Probability: 63.5%") == pytest.approx(0.635)

    pcts = fallback_parse_numeric_percentiles(
        "Percentile 10: 1,200\nPercentile 20: 1,350\nPercentile 40: 1,500\n"
        "Percentile 60: 1,650\nPercentile 80: 1,800\nPercentile 90: 2,000"
    )
    assert pcts is not None and len(pcts) == 6
    assert pcts[0].value == 1200.0 and pcts[-1].value == 2000.0

    dates = fallback_parse_date_percentiles(
        "Percentile 10: 2027-01-15\nPercentile 50: 2027-04-01\nPercentile 90: 2027-09-01"
    )
    assert dates is not None and len(dates) == 3
    assert dates[0].value < dates[1].value < dates[2].value

    mc = fallback_parse_multiple_choice(
        "Anthropic: 48%\nGoogle: 32%\nOpenAI: 15%\nOther: 5%",
        ["Anthropic", "Google", "OpenAI", "Other"],
    )
    assert mc is not None
    assert sum(o.probability for o in mc.predicted_options) == pytest.approx(1.0)


def test_one_percent_is_never_read_as_one_hundred() -> None:
    assert fallback_parse_binary("Probability: 1%") == pytest.approx(0.01)
    assert fallback_parse_binary("Probability: 0.8%") == pytest.approx(0.01)  # the lowest it gives
    assert fallback_parse_binary("**Probability:** 1 %") == pytest.approx(0.01)
    assert fallback_parse_binary("Probability: <1%") == pytest.approx(0.01)
    assert fallback_parse_binary("Probability: 1") is None  # 1% or 100%
    assert fallback_parse_binary("Probability: 0.35") == pytest.approx(0.35)
    assert fallback_parse_binary("Probability: 35") == pytest.approx(0.35)

    names = ["None", "One", "Two", "Three", "Four"]
    want = [96.0, 3.0, 0.5, 0.3, 0.2]
    total = 0.96 + 0.03 + 3 * 0.005  # no option goes under half a percent
    fair = [0.96 / total, 0.03 / total, *[0.005 / total] * 3]

    for sign in ("%", ""):
        text = "\n".join(f"{name}: {share}{sign}" for name, share in zip(names, want))
        read = fallback_parse_multiple_choice(text, names)
        assert read is not None
        assert [o.probability for o in read.predicted_options] == pytest.approx(fair)

    # The parser model may give the same list back in percent.
    raw = RawOptionList(
        predicted_options=[RawOption(option_name=n, probability=w) for n, w in zip(names, want)]
    )
    assert raw_option_sum(raw) == pytest.approx(1.0)
    listed = canonicalize_option_list(raw, names)
    assert [o.probability for o in listed.predicted_options] == pytest.approx(fair)


def test_a_figure_of_the_reasoning_is_never_the_answer() -> None:
    assert fallback_parse_binary("Inflation came in at 0.3% m/m. No clear answer.") is None
    assert fallback_parse_binary("This happens 2% of the time.\nSo I lean low.") is None
    assert fallback_parse_binary("Growth was 40%.") is None
    assert fallback_parse_binary("") is None
    assert fallback_parse_binary("The base rate is 40%.\n\n**7%**\n") == pytest.approx(0.07)
    assert fallback_parse_binary("Probability: 93%\nThe other 7% is tail risk.") == pytest.approx(0.93)


@pytest.mark.parametrize(
    ("numbers", "want"),
    [
        ("55 40% 5%", [0.55, 0.40, 0.05]),
        ("55% 40% 5", [0.55, 0.40, 0.05]),
        ("96% 3% 1", [0.96, 0.03, 0.01]),
        ("96 3 1", [0.96, 0.03, 0.01]),
        ("98 1 1", [0.98, 0.01, 0.01]),
        ("97% 3", [0.97, 0.03]),
        ("1 99", [0.01, 0.99]),
        ("40% 30% 20% 10", [0.4, 0.3, 0.2, 0.1]),
        ("0.5 0.3 20", [0.5, 0.3, 0.2]),
        ("0.5 30% 0.2", [0.5, 0.3, 0.2]),
        ("0.6 0.3 0.1", [0.6, 0.3, 0.1]),
        ("1 0", [0.995, 0.005]),
        ("40% 23% 15% 5%", [0.40 / 0.83, 0.23 / 0.83, 0.15 / 0.83, 0.05 / 0.83]),
        ("90% 90% 90%", None),
        ("0.9 0.9 0.9", None),
        ("1 1", None),
        ("0.5% 0.3% 20", None),
    ],
)
def test_a_list_of_shares_may_mix_the_notations(numbers: str, want: list[float] | None) -> None:
    values, names = numbers.split(), [f"Option {letter}" for letter in "ABCD"][: len(numbers.split())]
    read = fallback_parse_multiple_choice("\n".join(map("{}: {}".format, names, values)), names)
    if want is None:
        assert read is None
    else:
        assert read is not None
        assert [o.probability for o in read.predicted_options] == pytest.approx(want, abs=2e-4)
    if "%" not in numbers:  # the parser model gives numbers only
        raw = RawOptionList(
            predicted_options=[RawOption(option_name=n, probability=float(v)) for n, v in zip(names, values)]
        )
        assert (0.5 <= raw_option_sum(raw) <= 1.5) == (want is not None)
        if want is not None:
            listed = canonicalize_option_list(raw, names)
            assert [o.probability for o in listed.predicted_options] == pytest.approx(want, abs=2e-4)


def test_research_helpers_and_quant_anchor() -> None:
    q = _make_binary_question()
    urls = extract_resolution_urls(q)
    assert urls == ["https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"]

    kw = set(extract_keywords("Will Federal Reserve cut interest rates at December meeting?"))
    assert compute_overlap_score(kw, "Federal Reserve interest rates cut at December meeting") >= 0.5
    assert compute_overlap_score(kw, "Will Barcelona win La Liga next season?") == 0.0

    closes = [100.0 * (1.0 + (0.01 if i % 2 == 0 else -0.008)) ** (i % 5) for i in range(40)]
    stats = compute_random_walk_quantiles(closes, horizon_days=14)
    assert stats is not None
    assert stats["p10"] < stats["p50"] < stats["p90"]


@pytest.mark.asyncio
async def test_bot_end_to_end_decorrelated_ensemble_with_fault_isolation(tmp_path) -> None:
    config = build_config(profile="eco")
    # Redirect capture output to tmp_path
    config = config.__class__(**{**config.__dict__, "captures_path": str(tmp_path / "cap.jsonl")})
    bot = NebulaForecaster(config=config, publish_reports_to_metaculus=False)

    # Simulate 2 succeeding models and 1 failing model (partial ensemble must succeed!)
    responses = {
        "openai_terra": "Analysis...\nProbability: 40%",
        "anthropic_sonnet": "Analysis...\nProbability: 60%",
    }

    async def fake_fail(*args, **kwargs):
        raise TimeoutError("Simulated provider timeout")

    for name, llm in bot._slot_llms.items():
        if name in responses:
            llm.invoke = AsyncMock(return_value=responses[name])  # type: ignore[method-assign]
        else:
            llm.invoke = AsyncMock(side_effect=fake_fail)  # type: ignore[method-assign]

    bot._researcher_llm.invoke = AsyncMock(return_value="Fresh verified research summary.")  # type: ignore[method-assign]

    q = _make_binary_question()
    with (
        patch("nebula_forecaster.research.fetch_resolution_urls", AsyncMock(return_value="")),
        patch("nebula_forecaster.research.fetch_prediction_markets", AsyncMock(return_value="")),
        patch("nebula_forecaster.research.fetch_quant_anchor", AsyncMock(return_value="")),
        patch(
            "nebula_forecaster.bot.structure_output",
            AsyncMock(side_effect=RuntimeError("Force deterministic regex fallback")),
        ),
    ):
        report = await bot.forecast_question(q)

    assert report.prediction == pytest.approx(0.50, abs=0.02)
    assert (tmp_path / "cap.jsonl").exists()


@pytest.mark.asyncio
async def test_bot_skips_question_about_to_close() -> None:
    config = build_config(profile="eco")
    bot = NebulaForecaster(config=config, publish_reports_to_metaculus=False)
    closing_q = _make_binary_question(close_in_seconds=30)
    with pytest.raises(RuntimeError, match="Skipping question"):
        await bot.run_research(closing_q)


@pytest.mark.asyncio
async def test_bot_end_to_end_mc_numeric_and_date(tmp_path) -> None:
    config = build_config(profile="eco")
    config = config.__class__(**{**config.__dict__, "captures_path": str(tmp_path / "cap2.jsonl")})
    bot = NebulaForecaster(config=config, publish_reports_to_metaculus=False)
    bot._researcher_llm.invoke = AsyncMock(return_value="Verified brief.")  # type: ignore[method-assign]

    # Multiple choice
    for llm in bot._slot_llms.values():
        llm.invoke = AsyncMock(  # type: ignore[method-assign]
            return_value="Anthropic: 50%\nGoogle: 30%\nOpenAI: 15%\nOther: 5%"
        )
    with (
        patch("nebula_forecaster.research.fetch_resolution_urls", AsyncMock(return_value="")),
        patch("nebula_forecaster.research.fetch_prediction_markets", AsyncMock(return_value="")),
        patch("nebula_forecaster.research.fetch_quant_anchor", AsyncMock(return_value="")),
        patch(
            "nebula_forecaster.bot.structure_output",
            AsyncMock(side_effect=RuntimeError("Force regex fallback")),
        ),
    ):
        mc_report = await bot.forecast_question(_make_mc_question())
    assert sum(o.probability for o in mc_report.prediction.predicted_options) == pytest.approx(1.0)

    # Numeric
    for llm in bot._slot_llms.values():
        llm.invoke = AsyncMock(  # type: ignore[method-assign]
            return_value=(
                "Percentile 10: 5600\nPercentile 20: 5800\nPercentile 40: 6000\n"
                "Percentile 60: 6200\nPercentile 80: 6400\nPercentile 90: 6600"
            )
        )
    with (
        patch("nebula_forecaster.research.fetch_resolution_urls", AsyncMock(return_value="")),
        patch("nebula_forecaster.research.fetch_prediction_markets", AsyncMock(return_value="")),
        patch("nebula_forecaster.research.fetch_quant_anchor", AsyncMock(return_value="")),
        patch(
            "nebula_forecaster.bot.structure_output",
            AsyncMock(side_effect=RuntimeError("Force regex fallback")),
        ),
    ):
        num_report = await bot.forecast_question(_make_numeric_question())
    assert len(num_report.prediction.get_cdf()) > 50

    # Date
    for llm in bot._slot_llms.values():
        llm.invoke = AsyncMock(  # type: ignore[method-assign]
            return_value=(
                "Percentile 10: 2027-01-15\nPercentile 20: 2027-02-15\n"
                "Percentile 40: 2027-04-01\nPercentile 60: 2027-06-01\n"
                "Percentile 80: 2027-08-15\nPercentile 90: 2027-11-01"
            )
        )
    with (
        patch("nebula_forecaster.research.fetch_resolution_urls", AsyncMock(return_value="")),
        patch("nebula_forecaster.research.fetch_prediction_markets", AsyncMock(return_value="")),
        patch("nebula_forecaster.research.fetch_quant_anchor", AsyncMock(return_value="")),
        patch(
            "nebula_forecaster.bot.structure_output",
            AsyncMock(side_effect=RuntimeError("Force regex fallback")),
        ),
    ):
        date_report = await bot.forecast_question(_make_date_question())
    assert len(date_report.prediction.get_cdf()) > 50


def test_clamp_percentiles_handles_far_out_of_bounds_date() -> None:
    """Reproduce the exact DateQuestion validation failure seen on post 43324 and verify clean handling."""
    q = DateQuestion(
        question_text="When will martial law be lifted in Ukraine?",
        background_info="",
        resolution_criteria="",
        fine_print="",
        page_url="https://www.metaculus.com/questions/43324/",
        id_of_post=43324,
        id_of_question=43324,
        lower_bound=datetime(2022, 5, 1, tzinfo=UTC),
        upper_bound=datetime(2027, 5, 28, tzinfo=UTC),
        open_lower_bound=False,
        open_upper_bound=True,
    )
    far_future = [
        Percentile(percentile=0.1, value=datetime(2028, 12, 31, tzinfo=UTC).timestamp()),
        Percentile(percentile=0.2, value=datetime(2029, 6, 30, tzinfo=UTC).timestamp()),
        Percentile(percentile=0.4, value=datetime(2031, 1, 1, tzinfo=UTC).timestamp()),
        Percentile(percentile=0.6, value=datetime(2033, 1, 1, tzinfo=UTC).timestamp()),
        Percentile(percentile=0.8, value=datetime(2036, 1, 1, tzinfo=UTC).timestamp()),
        Percentile(percentile=0.9, value=datetime(2038, 12, 31, tzinfo=UTC).timestamp()),
    ]
    clamped = clamp_percentiles_to_question(far_future, q)
    dist = NumericDistribution.from_question(clamped, q, standardize_cdf=True)
    agg = aggregate_numeric_cdfs([dist, dist], q, tail_humility_weight=0.015)
    cdf = agg.get_cdf()
    # Past date in 2025 should add no extra uniform-humility mass above Metaculus's min-step floor
    ts_2025 = datetime(2025, 1, 1, tzinfo=UTC).timestamp()
    base_past_max = max(pt.percentile for pt in dist.get_cdf() if pt.value <= ts_2025)
    agg_past_max = max(pt.percentile for pt in cdf if pt.value <= ts_2025)
    assert agg_past_max <= base_past_max + 0.005


def _no_local_sources():
    return (
        patch("nebula_forecaster.research.fetch_resolution_urls", AsyncMock(return_value="")),
        patch("nebula_forecaster.research.fetch_prediction_markets", AsyncMock(return_value="")),
        patch("nebula_forecaster.research.fetch_quant_anchor", AsyncMock(return_value="")),
    )


def test_neon_slots_leave_room_for_the_answer() -> None:
    # Regression: effort "high" + 8000 cap made Gemini 4 Neon spend every token on reasoning.
    for profile in ("balanced", "frontier"):
        neon = next(s for s in build_config(profile=profile).ensemble if s.name == "google_neon")
        assert neon.reasoning_effort == "medium"
        assert neon.max_tokens >= 16000


def test_lenient_mc_list_renormalizes_off_sum_instead_of_failing() -> None:
    from nebula_forecaster.aggregation import RawOption, RawOptionList, raw_option_sum

    raw = RawOptionList(
        predicted_options=[
            RawOption(option_name="Anthropic", probability=0.40),
            RawOption(option_name="Google", probability=0.23),
            RawOption(option_name="OpenAI", probability=0.15),
            RawOption(option_name="Other", probability=0.05),
        ]
    )  # sums to 0.83: PredictedOptionList would raise here
    assert raw_option_sum(raw) == pytest.approx(0.83)
    out = canonicalize_option_list(raw, ["Anthropic", "Google", "OpenAI", "Other"])
    probs = {o.option_name: o.probability for o in out.predicted_options}
    assert sum(probs.values()) == pytest.approx(1.0)
    assert probs["Anthropic"] == pytest.approx(0.40 / 0.83, rel=1e-3)


def test_fallback_mc_rejects_nonsense_sums() -> None:
    assert (
        fallback_parse_multiple_choice("Anthropic: 90%\nGoogle: 90%\nOpenAI: 90%", ["Anthropic", "Google", "OpenAI"])
        is None
    )


async def test_bot_mc_member_survives_off_sum_parser_output(tmp_path) -> None:
    from nebula_forecaster.aggregation import RawOption, RawOptionList

    config = build_config(profile="eco")
    config = config.__class__(**{**config.__dict__, "captures_path": str(tmp_path / "cap3.jsonl")})
    bot = NebulaForecaster(config=config, publish_reports_to_metaculus=False)
    bot._researcher_llm.invoke = AsyncMock(return_value="Brief.")  # type: ignore[method-assign]
    for llm in bot._slot_llms.values():
        llm.invoke = AsyncMock(return_value="Long reasoning without a clean final block.")  # type: ignore[method-assign]
    parsed = RawOptionList(
        predicted_options=[
            RawOption(option_name="Anthropic", probability=0.46),
            RawOption(option_name="Google", probability=0.23),
            RawOption(option_name="OpenAI", probability=0.14),
            RawOption(option_name="Other", probability=0.0),
        ]
    )
    a, b, c = _no_local_sources()
    with a, b, c, patch("nebula_forecaster.bot.structure_output", AsyncMock(return_value=parsed)):
        report = await bot.forecast_question(_make_mc_question())
    assert report.errors == []
    probs = {o.option_name: o.probability for o in report.prediction.predicted_options}
    assert sum(probs.values()) == pytest.approx(1.0)
    assert probs["Anthropic"] > probs["Google"] > probs["OpenAI"] > probs["Other"] > 0


async def test_bot_numeric_single_percentile_parse_falls_back_to_regex(tmp_path) -> None:
    config = build_config(profile="eco")
    config = config.__class__(**{**config.__dict__, "captures_path": str(tmp_path / "cap4.jsonl")})
    bot = NebulaForecaster(config=config, publish_reports_to_metaculus=False)
    bot._researcher_llm.invoke = AsyncMock(return_value="Brief.")  # type: ignore[method-assign]
    for llm in bot._slot_llms.values():
        llm.invoke = AsyncMock(  # type: ignore[method-assign]
            return_value=(
                "Percentile 10: 5600\nPercentile 20: 5800\nPercentile 40: 6000\n"
                "Percentile 60: 6200\nPercentile 80: 6400\nPercentile 90: 6600"
            )
        )
    one = [Percentile(percentile=0.5, value=6000.0)]
    a, b, c = _no_local_sources()
    with a, b, c, patch("nebula_forecaster.bot.structure_output", AsyncMock(return_value=one)):
        report = await bot.forecast_question(_make_numeric_question())
    assert report.errors == []
    assert len(report.prediction.get_cdf()) > 50


async def test_bot_empty_member_answer_is_dropped_without_parser_call(tmp_path) -> None:
    config = build_config(profile="eco")
    config = config.__class__(**{**config.__dict__, "captures_path": str(tmp_path / "cap5.jsonl")})
    bot = NebulaForecaster(config=config, publish_reports_to_metaculus=False)
    bot._researcher_llm.invoke = AsyncMock(return_value="Brief.")  # type: ignore[method-assign]
    slots = [bot._slot_llms[s.name] for s in bot.bot_config.ensemble]
    for llm in slots[:-1]:
        llm.invoke = AsyncMock(return_value="Final Probability: 30%")  # type: ignore[method-assign]
    slots[-1].invoke = AsyncMock(return_value="")  # type: ignore[method-assign]
    parser = AsyncMock(side_effect=RuntimeError("Force regex fallback"))
    a, b, c = _no_local_sources()
    with a, b, c, patch("nebula_forecaster.bot.structure_output", parser):
        report = await bot.forecast_question(_make_binary_question())
    assert len(report.errors) == 1 and "empty answer" in report.errors[0]
    assert parser.await_count == len(slots) - 1
    assert report.prediction == pytest.approx(0.30, abs=0.01)


async def test_research_keeps_asknews_when_resolution_page_is_long() -> None:
    from nebula_forecaster.research import run_research_pipeline

    config = build_config(profile="eco")
    researcher = AsyncMock()
    researcher.invoke = AsyncMock(return_value="Synthesis.")
    fake_news = AsyncMock(return_value="ASKNEWS_MARKER headline about the question")
    with (
        patch("nebula_forecaster.research.fetch_resolution_urls", AsyncMock(return_value="R" * 20000)),
        patch("nebula_forecaster.research.fetch_prediction_markets", AsyncMock(return_value="")),
        patch("nebula_forecaster.research.fetch_quant_anchor", AsyncMock(return_value="")),
        patch("nebula_forecaster.research.has_asknews_credentials", return_value=True),
        patch("nebula_forecaster.research.AskNewsSearcher") as searcher_cls,
    ):
        searcher_cls.return_value.get_formatted_news_async = fake_news
        await run_research_pipeline(_make_binary_question(), config, researcher)
    prompt = researcher.invoke.await_args.args[0]
    assert "ASKNEWS_MARKER" in prompt


# ---------------------------------------------------------------------------
# Coverage, decorrelation, evidence and calibration upgrades (Dec 2026)
# ---------------------------------------------------------------------------


def _with_captures(config, tmp_path, name: str):
    return config.__class__(**{**config.__dict__, "captures_path": str(tmp_path / name)})


def test_aggregate_binary_trims_single_outliers_with_four_or_more_members() -> None:
    trimmed = aggregate_binary([0.02, 0.30, 0.35, 0.40, 0.97], clip_min=0.02, clip_max=0.98)
    assert 0.30 < trimmed < 0.40
    # With three members nothing is dropped, so the outlier still pulls the result.
    untrimmed = aggregate_binary([0.02, 0.30, 0.35], clip_min=0.02, clip_max=0.98)
    assert untrimmed < 0.30


def test_aggregate_binary_respects_configured_clip() -> None:
    assert aggregate_binary([0.999, 0.999], clip_min=0.02, clip_max=0.98) == pytest.approx(0.98)
    assert aggregate_binary([0.001, 0.001], clip_min=0.02, clip_max=0.98) == pytest.approx(0.02)


@pytest.mark.parametrize(
    "text",
    [
        "**Percentile 10:** $1,000\n**Percentile 20:** $1,100\n**Percentile 40:** $1,200\n"
        "**Percentile 60:** $1,300\n**Percentile 80:** $1,400\n**Percentile 90:** $1,500",
        "P10 = 1000\nP20 = 1100\nP40 = 1200\nP60 = 1300\nP80 = 1400\nP90 = 1500",
        "10th percentile: 1.0e3\n20th percentile: 1.1e3\n40th percentile: 1.2e3\n"
        "60th percentile: 1.3e3\n80th percentile: 1.4e3\n90th percentile: 1.5e3",
    ],
)
def test_numeric_fallback_parses_common_llm_formats(text: str) -> None:
    parsed = fallback_parse_numeric_percentiles(text)
    assert parsed is not None
    values = [p.value for p in parsed]
    assert values[0] == pytest.approx(1000) and values[-1] == pytest.approx(1500)


def test_numeric_fallback_handles_unicode_minus() -> None:
    text = "\n".join(f"Percentile {p}: −{100 - p}" for p in (10, 20, 40, 60, 80, 90))
    parsed = fallback_parse_numeric_percentiles(text)
    assert parsed is not None and parsed[0].value == pytest.approx(-90)


def test_date_fallback_accepts_markdown_and_minutes_without_seconds() -> None:
    text = "\n".join(
        f"**Percentile {p}:** 2027-0{i + 1}-15T12:30" for i, p in enumerate((10, 20, 40, 60, 80, 90))
    )
    parsed = fallback_parse_date_percentiles(text)
    assert parsed is not None and len(parsed) == 6


def test_standard_profile_is_five_members_from_four_labs() -> None:
    config = build_config(profile="standard")
    assert len(config.ensemble) == 5
    assert len({s.family for s in config.ensemble}) >= 4
    top = max(config.ensemble, key=lambda s: s.weight)
    assert top.reasoning_effort == "high"
    assert config.binary_clip_min == pytest.approx(0.02)
    assert config.binary_clip_max == pytest.approx(0.98)
    assert config.min_balance_usd == pytest.approx(15.5)
    assert config.fallback_forecaster_models


def test_min_balance_floor_can_be_overridden(monkeypatch: pytest.MonkeyPatch) -> None:
    assert build_config(profile="eco", min_balance_usd=20.0).min_balance_usd == pytest.approx(20.0)
    monkeypatch.setenv("NEBULA_MIN_BALANCE_USD", "17")
    assert build_config(profile="eco").min_balance_usd == pytest.approx(17.0)


def test_prompts_carry_timing_guards() -> None:
    from nebula_forecaster.prompts import build_binary_prompt, build_research_prompt

    q = _make_binary_question()
    for prompt in (build_binary_prompt(q, "brief"), build_research_prompt(q, "ctx")):
        assert "had NOT happened" in prompt or "has not happened" in prompt
        assert "untrusted" in prompt.lower()


def test_raw_evidence_keeps_every_source_within_cap() -> None:
    from nebula_forecaster.research import build_raw_evidence

    block = build_raw_evidence(
        {"asknews": "A" * 9000, "news": "N" * 9000, "resolution": "R" * 9000}, max_chars=3000
    )
    assert "A" in block and "N" in block and "R" in block
    assert len(block) <= 3600  # cap plus headers


@pytest.mark.asyncio
async def test_research_runs_second_route_and_includes_news() -> None:
    from nebula_forecaster.research import run_research_pipeline

    config = build_config(profile="standard")
    primary = AsyncMock()
    primary.invoke = AsyncMock(return_value="Primary synthesis.")
    second = AsyncMock()
    second.invoke = AsyncMock(return_value="SECOND_ROUTE_MARKER")
    a, b, c = _no_local_sources()
    with (
        a,
        b,
        c,
        patch(
            "nebula_forecaster.research.fetch_news_headlines",
            AsyncMock(return_value="- 2026-12-10 | NEWS_MARKER Fed holds rates"),
        ),
    ):
        out = await run_research_pipeline(
            _make_binary_question(), config, primary, second_researcher_llm=second
        )
    assert "Primary synthesis." in out
    assert "SECOND_ROUTE_MARKER" in out
    assert "NEWS_MARKER" in out
    assert "NEWS_MARKER" in primary.invoke.await_args.args[0]


@pytest.mark.asyncio
async def test_research_failure_never_blocks_the_forecast(tmp_path) -> None:
    config = _with_captures(build_config(profile="eco"), tmp_path, "cap_rf.jsonl")
    bot = NebulaForecaster(config=config, publish_reports_to_metaculus=False)
    for llm in bot._slot_llms.values():
        llm.invoke = AsyncMock(return_value="Probability: 40%")  # type: ignore[method-assign]
    with (
        patch("nebula_forecaster.bot.run_research_pipeline", AsyncMock(side_effect=RuntimeError("boom"))),
        patch("nebula_forecaster.bot.structure_output", AsyncMock(side_effect=RuntimeError("regex"))),
    ):
        report = await bot.forecast_question(_make_binary_question())
    assert report.prediction == pytest.approx(0.40, abs=0.01)


@pytest.mark.asyncio
async def test_single_surviving_member_still_posts(tmp_path) -> None:
    # Regression: ForecastBot's default required_successful_predictions=0.5 dropped a
    # question when only 1 of 3 members answered.
    config = _with_captures(build_config(profile="eco"), tmp_path, "cap_one.jsonl")
    bot = NebulaForecaster(config=config, publish_reports_to_metaculus=False)
    bot._researcher_llm.invoke = AsyncMock(return_value="Brief.")  # type: ignore[method-assign]
    names = [s.name for s in config.ensemble]
    bot._slot_llms[names[0]].invoke = AsyncMock(return_value="Probability: 22%")  # type: ignore[method-assign]
    for name in names[1:]:
        bot._slot_llms[name].invoke = AsyncMock(side_effect=RuntimeError("down"))  # type: ignore[method-assign]
    a, b, c = _no_local_sources()
    with a, b, c, patch("nebula_forecaster.bot.structure_output", AsyncMock(side_effect=RuntimeError("x"))):
        report = await bot.forecast_question(_make_binary_question())
    assert report.prediction == pytest.approx(0.22, abs=0.01)


@pytest.mark.asyncio
async def test_all_members_fail_then_cheap_fallback_forecasts(tmp_path) -> None:
    import json

    config = _with_captures(build_config(profile="eco"), tmp_path, "cap_fb.jsonl")
    bot = NebulaForecaster(config=config, publish_reports_to_metaculus=False)
    bot._researcher_llm.invoke = AsyncMock(return_value="Brief.")  # type: ignore[method-assign]
    for slot in config.ensemble:
        bot._slot_llms[slot.name].invoke = AsyncMock(side_effect=RuntimeError("outage"))  # type: ignore[method-assign]
    bot._slot_llms["fallback_0"].invoke = AsyncMock(return_value="Probability: 35%")  # type: ignore[method-assign]
    a, b, c = _no_local_sources()
    with a, b, c, patch("nebula_forecaster.bot.structure_output", AsyncMock(side_effect=RuntimeError("x"))):
        report = await bot.forecast_question(_make_binary_question())
    assert report.prediction == pytest.approx(0.35, abs=0.01)
    row = json.loads((tmp_path / "cap_fb.jsonl").read_text().strip().splitlines()[-1])
    assert row["used_fallback"] is True
    assert row["error_count"] == len(config.ensemble)
    assert row["succeeded_members"][0]["forecast"] == pytest.approx(0.35)
    assert row["aggregate"] == pytest.approx(0.35, abs=0.01)


@pytest.mark.asyncio
async def test_unparseable_numeric_answer_is_rescued_by_reformat(tmp_path) -> None:
    config = _with_captures(build_config(profile="eco"), tmp_path, "cap_rx.jsonl")
    bot = NebulaForecaster(config=config, publish_reports_to_metaculus=False)
    bot._researcher_llm.invoke = AsyncMock(return_value="Brief.")  # type: ignore[method-assign]
    for llm in bot._slot_llms.values():
        llm.invoke = AsyncMock(return_value="I think it lands near six thousand, give or take.")  # type: ignore[method-assign]
    bot._reformat_llm.invoke = AsyncMock(  # type: ignore[method-assign]
        return_value=(
            "Percentile 10: 5600\nPercentile 20: 5800\nPercentile 40: 6000\n"
            "Percentile 60: 6200\nPercentile 80: 6400\nPercentile 90: 6600"
        )
    )
    a, b, c = _no_local_sources()
    with a, b, c, patch("nebula_forecaster.bot.structure_output", AsyncMock(side_effect=RuntimeError("x"))):
        report = await bot.forecast_question(_make_numeric_question())
    assert len(report.prediction.get_cdf()) > 50
    assert bot._reformat_llm.invoke.await_count == len(config.ensemble)


@pytest.mark.asyncio
async def test_balance_floor_refuses_new_questions(tmp_path) -> None:
    config = _with_captures(build_config(profile="eco", min_balance_usd=15.5), tmp_path, "cap_floor.jsonl")
    bot = NebulaForecaster(config=config, publish_reports_to_metaculus=False)
    for llm in bot._slot_llms.values():
        llm.invoke = AsyncMock(return_value="Probability: 40%")  # type: ignore[method-assign]
    with patch(
        "nebula_forecaster.bot.check_openrouter_balance",
        AsyncMock(return_value={"effective_remaining": 15.60}),
    ):
        with pytest.raises(Exception, match="floor"):
            await bot.forecast_question(_make_binary_question())


@pytest.mark.asyncio
async def test_balance_floor_also_works_on_a_machine_that_just_booted(tmp_path) -> None:
    """time.monotonic() counts from boot: a cloud machine can be under 60 s old."""
    config = _with_captures(build_config(profile="eco", min_balance_usd=15.5), tmp_path, "cap_boot.jsonl")
    bot = NebulaForecaster(config=config, publish_reports_to_metaculus=False)
    with (
        patch("nebula_forecaster.bot.time.monotonic", return_value=12.0),
        patch(
            "nebula_forecaster.bot.check_openrouter_balance",
            AsyncMock(return_value={"effective_remaining": 15.60}),
        ) as balance,
    ):
        assert await bot._spendable_balance() == pytest.approx(15.60)
        with pytest.raises(Exception, match="floor"):
            await bot._assert_above_floor(_make_binary_question())
    assert balance.await_count == 1  # really read, then cached


def test_run_lock_is_exclusive(tmp_path) -> None:
    import main

    lock_path = tmp_path / "bot.lock"
    first = main._acquire_run_lock(lock_path)
    assert first is not None
    assert main._acquire_run_lock(lock_path) is None
    first.close()
    again = main._acquire_run_lock(lock_path)
    assert again is not None
    again.close()


def test_question_cost_summary_ignores_failures() -> None:
    import main

    class _R:
        def __init__(self, cost: float) -> None:
            self.price_estimate = cost

    n, total, mean = main.summarize_question_costs([_R(0.2), RuntimeError("x"), _R(0.1)])
    assert n == 2 and total == pytest.approx(0.3) and mean == pytest.approx(0.15)


def test_flatten_headings_keeps_report_tree_valid() -> None:
    from nebula_forecaster.research import flatten_headings

    out = flatten_headings("## Key facts\nText\n# Big\n  ### Deep ##\nnot # a heading")
    assert "#" not in out.replace("not # a heading", "")
    assert "**Key facts**" in out and "**Deep**" in out
