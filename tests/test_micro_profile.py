"""Offline tests for the experimental `micro` budget profile and its plumbing."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import main
from nebula_forecaster.bot import NebulaForecaster
from nebula_forecaster.config import PROFILES, build_config


def test_micro_profile_loads_three_cheap_members_from_three_labs() -> None:
    config = build_config(profile="micro")
    assert config.profile == "micro"
    assert [s.model for s in config.ensemble] == [
        "openrouter/google/gemini-3.8-flash",
        "openrouter/z-ai/glm-5.3",
        "openrouter/deepseek/deepseek-v4-flash",
    ]
    assert len({s.family for s in config.ensemble}) == 3
    assert all(s.max_tokens <= 6000 for s in config.ensemble)
    # The money floor and the clip are the same as in every other profile.
    assert config.min_balance_usd == pytest.approx(15.5)
    assert config.binary_clip_min == pytest.approx(0.02)
    assert config.fallback_forecaster_models


def test_micro_keeps_live_web_research_on_one_search_route() -> None:
    config = build_config(profile="micro")
    assert config.researcher_model == "openrouter/perplexity/sonar"
    assert config.second_researcher_model is None
    assert config.researcher_fallback_model.endswith(":online")
    # Sonar rejects the `reasoning` parameter.
    assert config.researcher_reasoning_effort is None
    assert config.researcher_max_tokens == 3000
    # Free sources stay on.
    assert config.enable_news_rss and config.enable_asknews and config.enable_resolution_fetch


def test_micro_does_not_change_the_other_profiles() -> None:
    for profile in ("standard", "balanced", "eco", "frontier"):
        config = build_config(profile=profile)
        assert config.researcher_model == "openrouter/google/gemini-4-hydrogen:online"
        assert config.researcher_fallback_model == "openrouter/openai/gpt-6.2-sol:online"
        assert config.second_researcher_model == "openrouter/perplexity/sonar"
        assert config.researcher_reasoning_effort == "low"
        assert config.researcher_max_tokens == 4000
    assert set(PROFILES) == {"standard", "balanced", "eco", "frontier", "micro", "agent"}


def test_environment_still_overrides_the_micro_researcher(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEBULA_RESEARCHER_MODEL", "openrouter/openai/gpt-6-luna:online")
    assert build_config(profile="micro").researcher_model == "openrouter/openai/gpt-6-luna:online"


def test_micro_bot_builds_and_sends_no_reasoning_to_sonar() -> None:
    bot = NebulaForecaster(config=build_config(profile="micro"), publish_reports_to_metaculus=False)
    assert bot._second_researcher_llm is None
    assert "reasoning" not in bot._researcher_llm.litellm_kwargs
    assert bot._researcher_llm.litellm_kwargs["max_tokens"] == 3000
    assert set(bot._slot_llms) >= {"google_flash", "zai_glm", "deepseek_flash"}
    standard = NebulaForecaster(config=build_config(profile="standard"), publish_reports_to_metaculus=False)
    assert standard._researcher_llm.litellm_kwargs["reasoning"] == {"effort": "low"}
    assert standard._researcher_llm.litellm_kwargs["max_tokens"] == 4000


def test_cli_accepts_the_micro_profile() -> None:
    args = main.parse_args(["--profile", "micro", "--dry-run", "--only-posts", "1", "2"])
    assert args.profile == "micro" and args.dry_run and args.only_posts == [1, 2]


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
