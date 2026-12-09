"""Centralized model roster, budget profiles, and runtime configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Literal

import httpx

BudgetProfile = Literal["balanced", "eco", "frontier"]


@dataclass(frozen=True)
class ModelSlot:
    """Single forecaster slot in the decorrelated ensemble."""

    name: str
    family: str
    model: str
    reasoning_effort: str | None = "high"
    weight: float = 1.0
    timeout: int = 240
    max_tokens: int = 8000


@dataclass(frozen=True)
class BotConfig:
    """Immutable run configuration recorded into provenance captures."""

    profile: BudgetProfile = "balanced"
    ensemble: tuple[ModelSlot, ...] = field(default_factory=tuple)
    researcher_model: str = "openrouter/google/gemini-4-hydrogen:online"
    researcher_fallback_model: str = "openrouter/openai/gpt-6.2-sol:online"
    parser_model: str = "openrouter/openai/gpt-6-luna-pro"
    max_research_chars: int = 16000
    tail_humility_weight: float = 0.05
    binary_clip_min: float = 0.01
    binary_clip_max: float = 0.99
    mc_prob_floor: float = 0.005
    max_concurrent_questions: int = 3
    max_run_cost_usd: float = 12.0
    min_seconds_before_close: int = 90
    fast_path_seconds_before_close: int = 360
    enable_prediction_markets: bool = True
    enable_quant_anchor: bool = True
    enable_resolution_fetch: bool = True
    enable_asknews: bool = True
    captures_path: str = "runs/captures.jsonl"


PROFILES: dict[BudgetProfile, tuple[ModelSlot, ...]] = {
    # ~$0.20-$0.25/question total across 3 independent labs (OpenAI + Anthropic + Google)
    "balanced": (
        ModelSlot(
            name="openai_sol",
            family="openai",
            model="openrouter/openai/gpt-6.2-sol",
            reasoning_effort="high",
            weight=1.0,
        ),
        ModelSlot(
            name="anthropic_opus",
            family="anthropic",
            model="openrouter/anthropic/claude-opus-5.5",
            reasoning_effort="high",
            weight=1.15,
        ),
        ModelSlot(
            name="google_neon",
            family="google",
            model="openrouter/google/gemini-4-neon",
            reasoning_effort="high",
            weight=1.0,
        ),
    ),
    # ~$0.09/question for smoke tests or tight-budget runs
    "eco": (
        ModelSlot(
            name="openai_terra",
            family="openai",
            model="openrouter/openai/gpt-6.1-terra",
            reasoning_effort="medium",
            weight=1.0,
        ),
        ModelSlot(
            name="anthropic_sonnet",
            family="anthropic",
            model="openrouter/anthropic/claude-sonnet-5.5",
            reasoning_effort="medium",
            weight=1.0,
        ),
        ModelSlot(
            name="google_hydrogen",
            family="google",
            model="openrouter/google/gemini-4-hydrogen",
            reasoning_effort="medium",
            weight=1.0,
        ),
    ),
    # ~$0.45/question for major $50k seasonal tournaments when donated credits are active
    "frontier": (
        ModelSlot(
            name="openai_astra",
            family="openai",
            model="openrouter/openai/gpt-6.2-astra",
            reasoning_effort="high",
            weight=1.15,
        ),
        ModelSlot(
            name="anthropic_opus",
            family="anthropic",
            model="openrouter/anthropic/claude-opus-5.5",
            reasoning_effort="high",
            weight=1.15,
        ),
        ModelSlot(
            name="google_neon",
            family="google",
            model="openrouter/google/gemini-4-neon",
            reasoning_effort="high",
            weight=1.0,
        ),
    ),
}


def build_config(
    profile: BudgetProfile = "balanced",
    max_run_cost_usd: float | None = None,
) -> BotConfig:
    """Create a BotConfig from a named budget profile and environment overrides."""
    if profile not in PROFILES:
        raise ValueError(f"Unknown profile {profile!r}. Choose from {list(PROFILES)}.")

    cost_cap = (
        max_run_cost_usd
        if max_run_cost_usd is not None
        else float(os.getenv("MAX_RUN_COST_USD", "12.0"))
    )

    return BotConfig(
        profile=profile,
        ensemble=PROFILES[profile],
        researcher_model=os.getenv(
            "NEBULA_RESEARCHER_MODEL",
            "openrouter/google/gemini-4-hydrogen:online",
        ),
        researcher_fallback_model=os.getenv(
            "NEBULA_RESEARCHER_FALLBACK_MODEL",
            "openrouter/openai/gpt-6.2-sol:online",
        ),
        parser_model=os.getenv(
            "NEBULA_PARSER_MODEL",
            "openrouter/openai/gpt-6-luna-pro",
        ),
        max_run_cost_usd=cost_cap,
    )


def has_asknews_credentials() -> bool:
    """Return True if AskNews API credentials are configured in the environment."""
    return bool(
        os.getenv("ASKNEWS_API_KEY")
        or (os.getenv("ASKNEWS_CLIENT_ID") and os.getenv("ASKNEWS_SECRET"))
    )


async def check_openrouter_balance(api_key: str | None = None) -> dict[str, float | str | None]:
    """Query OpenRouter's /auth/key endpoint to inspect credit usage and remaining limit."""
    key = api_key or os.getenv("OPENROUTER_API_KEY")
    if not key:
        return {"status": "missing_key", "limit": None, "limit_remaining": None, "usage": None}
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(
                "https://openrouter.ai/api/v1/auth/key",
                headers={"Authorization": f"Bearer {key}"},
            )
            resp.raise_for_status()
            data = resp.json().get("data", {})
            return {
                "status": "ok",
                "label": data.get("label"),
                "limit": data.get("limit"),
                "limit_remaining": data.get("limit_remaining"),
                "usage": data.get("usage"),
            }
    except Exception as exc:
        return {
            "status": f"error: {type(exc).__name__}",
            "limit": None,
            "limit_remaining": None,
            "usage": None,
        }
