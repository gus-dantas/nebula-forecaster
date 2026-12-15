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
    aggregate_binary,
    aggregate_multiple_choice,
    aggregate_numeric_cdfs,
    canonicalize_option_list,
    clamp_percentiles_to_question,
    fallback_parse_binary,
    fallback_parse_date_percentiles,
    fallback_parse_multiple_choice,
    fallback_parse_numeric_percentiles,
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
    slots = list(bot._slot_llms.values())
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
