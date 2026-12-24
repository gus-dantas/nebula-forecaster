"""Centralized model roster, budget profiles, and runtime configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Literal

import httpx

BudgetProfile = Literal["standard", "balanced", "eco", "frontier", "micro", "agent"]

DEFAULT_PROFILE: BudgetProfile = "micro"

# Never let the shared OpenRouter balance fall under this (USD). The bot refuses to
# start, and stops between tournaments, once the spendable balance is at or below it.
DEFAULT_MIN_BALANCE_USD = 15.50

# Forecaster backend that replaces the ensemble with independent `claude -p` runs on a
# Claude subscription (see agent_backend.py). This setting is the dry run on given posts.
# Live use goes another way: a rule of tournaments.toml with `profile = "agent"`, and only
# on the machine that is allowed to use the subscription (agent_backend.not_ready_reason).
AGENT_BACKENDS = ("off", "claude-cli")
DEFAULT_AGENT_BACKEND = "off"

# The live agent: AGENT_RUNS independent runs of one model a question, median of the runs.
AGENT_MODEL = "claude-fable-5-2"
AGENT_RUNS = 3
AGENT_EFFORT = "high"
AGENT_RUN_TIMEOUT_SECONDS = 600
# The profile that takes a question the agent could not forecast.
AGENT_RESERVE_PROFILE: BudgetProfile = "micro"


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

    profile: BudgetProfile = DEFAULT_PROFILE
    ensemble: tuple[ModelSlot, ...] = field(default_factory=tuple)
    researcher_model: str = "openrouter/google/gemini-4-hydrogen:online"
    researcher_fallback_model: str = "openrouter/openai/gpt-6.2-sol:online"
    # Independent second search route (different search backend from the :online plugin).
    second_researcher_model: str | None = "openrouter/perplexity/sonar"
    # Request settings of the primary and fallback researcher. Perplexity Sonar does not
    # accept the `reasoning` parameter, so a profile that searches with it sets None.
    researcher_reasoning_effort: str | None = "low"
    researcher_max_tokens: int = 4000
    parser_model: str = "openrouter/openai/gpt-6-luna-pro"
    # Cheap model that re-writes a member's answer into the exact final format when
    # both the structured parser and the regex fallback fail.
    reformat_model: str = "openrouter/anthropic/claude-haiku-5.5"
    # Last-resort forecasters, tried in order, only when EVERY ensemble member failed.
    # A cheap forecast beats a missed question (missed questions score nothing).
    fallback_forecaster_models: tuple[str, ...] = (
        "openrouter/anthropic/claude-haiku-5.5",
        "openrouter/deepseek/deepseek-v4-pro",
    )
    max_research_chars: int = 20000
    # Raw (unsummarized) evidence passed straight to the forecasters, capped.
    max_raw_evidence_chars: int = 5000
    tail_humility_weight: float = 0.015
    # Clip binary forecasts to [0.02, 0.98]; no extremizing anywhere.
    binary_clip_min: float = 0.02
    binary_clip_max: float = 0.98
    min_balance_usd: float = DEFAULT_MIN_BALANCE_USD
    per_question_reserve_usd: float = 0.40
    # Which machine this run is: "local", "cloud", or "any" (no split). See ownership.py.
    runner: str = "any"
    enable_news_rss: bool = True
    mc_prob_floor: float = 0.005
    max_concurrent_questions: int = 3
    max_run_cost_usd: float = 12.0
    min_seconds_before_close: int = 90
    fast_path_seconds_before_close: int = 360
    market_pulse_max_seconds_before_close: int = 43200
    enable_prediction_markets: bool = True
    enable_quant_anchor: bool = True
    enable_resolution_fetch: bool = True
    enable_asknews: bool = True
    captures_path: str = "runs/captures.jsonl"
    # "off" (default) or "claude-cli". See AGENT_BACKENDS above.
    agent_backend: str = DEFAULT_AGENT_BACKEND


PROFILES: dict[BudgetProfile, tuple[ModelSlot, ...]] = {
    # Stopped since 24 Dec 2026 (no rule of tournaments.toml names it), target <= $0.25/question. Five decorrelated forecasts
    # from four labs: one strong high-effort member (GPT-6.2 Sol, the metac-agent Sol bot
    # averages ~19.5/question) plus the three eco members and a cheap xAI member (Grok is
    # weak solo but the most valuable ensemble member in the Mantic study, so weight < 1).
    "standard": (
        ModelSlot(
            name="openai_sol",
            family="openai",
            model="openrouter/openai/gpt-6.2-sol",
            reasoning_effort="high",
            weight=1.3,
            timeout=300,
            max_tokens=12000,
        ),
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
            max_tokens=12000,
        ),
        ModelSlot(
            name="xai_grok",
            family="xai",
            model="openrouter/x-ai/grok-4.3",
            reasoning_effort="medium",
            weight=0.8,
        ),
    ),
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
            # Gemini 4 Neon at effort "high" spent the whole 8000-token cap on hidden
            # reasoning and returned empty/truncated answers (~27% member loss, paid anyway).
            # Medium effort with a 16k cap measured 3.7k reasoning + full answer for $0.08.
            reasoning_effort="medium",
            weight=1.0,
            max_tokens=16000,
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
            # Gemini 4 Neon at effort "high" spent the whole 8000-token cap on hidden
            # reasoning and returned empty/truncated answers (~27% member loss, paid anyway).
            # Medium effort with a 16k cap measured 3.7k reasoning + full answer for $0.08.
            reasoning_effort="medium",
            weight=1.0,
            max_tokens=16000,
        ),
    ),
    # Cheap profile: target <= $0.05/question with live web research kept. Used only where a
    # rule of tournaments.toml names it, and as the reserve of the live `agent` profile.
    # Three cheap members from three labs; one search route (see PROFILE_OVERRIDES).
    # Weights are untested guesses. List prices checked on OpenRouter on 18 Dec 2026
    # (USD per 1M tokens in/out): gemini-3.8-flash 0.825/4.125, glm-5.3 0.0697/1.40,
    # deepseek-v4-flash 0.09/0.18.
    "micro": (
        ModelSlot(
            name="google_flash",
            family="google",
            model="openrouter/google/gemini-3.8-flash",
            # Hidden reasoning is billed at the output price: keep it low and capped.
            reasoning_effort="low",
            weight=1.2,
            max_tokens=5000,
        ),
        ModelSlot(
            name="zai_glm",
            family="zai",
            model="openrouter/z-ai/glm-5.3",
            reasoning_effort="medium",
            weight=1.0,
            max_tokens=6000,
        ),
        ModelSlot(
            name="deepseek_flash",
            family="deepseek",
            model="openrouter/deepseek/deepseek-v4-flash",
            reasoning_effort="medium",
            weight=0.8,
            max_tokens=6000,
        ),
    ),
    # Independent `claude -p` runs on the subscription of the machine's owner. Each run does
    # its own web research, so the research settings above are not used. Only AgentForecaster
    # can run it (agent_forecaster.py); where the tool may not run, `micro` takes its place.
    "agent": tuple(
        ModelSlot(
            name=f"agent_{number}",
            family="claude-cli",
            model=f"claude-cli/{AGENT_MODEL}",
            reasoning_effort=AGENT_EFFORT,
            timeout=AGENT_RUN_TIMEOUT_SECONDS,
        )
        for number in range(1, AGENT_RUNS + 1)
    ),
}

# Per-profile changes to the research route. A profile not listed here keeps the
# BotConfig defaults (two search routes). NEBULA_* environment variables still win.
PROFILE_OVERRIDES: dict[str, dict[str, object]] = {
    "micro": {
        # One search route instead of two: Perplexity Sonar (its own search index,
        # $1/$1 per 1M tokens + $0.005 per request) replaces gemini-4-hydrogen:online.
        "researcher_model": "openrouter/perplexity/sonar",
        "researcher_reasoning_effort": None,
        "researcher_max_tokens": 3000,
        # Only called when the primary researcher returns nothing.
        "researcher_fallback_model": "openrouter/openai/gpt-6-luna:online",
        "second_researcher_model": None,
    },
    # No paid last-resort model inside the agent: the reserve is the whole `micro` profile.
    # The subscription pays for the runs; only the rescue of a badly formatted answer costs
    # OpenRouter money (under a cent), so little is held back per question.
    "agent": {"fallback_forecaster_models": (), "per_question_reserve_usd": 0.05},
}


def build_config(
    profile: BudgetProfile = DEFAULT_PROFILE,
    max_run_cost_usd: float | None = None,
    min_balance_usd: float | None = None,
    runner: str | None = None,
    agent_backend: str | None = None,
) -> BotConfig:
    """Create a BotConfig from a named budget profile and environment overrides."""
    if profile not in PROFILES:
        raise ValueError(f"Unknown profile {profile!r}. Choose from {list(PROFILES)}.")

    backend = agent_backend or os.getenv("NEBULA_AGENT_BACKEND") or DEFAULT_AGENT_BACKEND
    backend = backend.strip().lower()
    if backend not in AGENT_BACKENDS:
        raise ValueError(f"Unknown agent backend {backend!r}. Choose from {list(AGENT_BACKENDS)}.")

    runner_name = (runner or os.getenv("NEBULA_RUNNER") or "any").strip().lower()
    if runner_name not in ("any", "local", "cloud"):
        raise ValueError(f"Unknown runner {runner_name!r}. Choose any, local or cloud.")

    cost_cap = (
        max_run_cost_usd
        if max_run_cost_usd is not None
        else float(os.getenv("MAX_RUN_COST_USD", "12.0"))
    )

    overrides = dict(PROFILE_OVERRIDES.get(profile, {}))
    default_researcher = str(
        overrides.pop("researcher_model", "openrouter/google/gemini-4-hydrogen:online")
    )
    default_fallback = str(
        overrides.pop("researcher_fallback_model", "openrouter/openai/gpt-6.2-sol:online")
    )

    return BotConfig(
        profile=profile,
        ensemble=PROFILES[profile],
        researcher_model=os.getenv("NEBULA_RESEARCHER_MODEL", default_researcher),
        researcher_fallback_model=os.getenv("NEBULA_RESEARCHER_FALLBACK_MODEL", default_fallback),
        **overrides,  # type: ignore[arg-type]
        parser_model=os.getenv(
            "NEBULA_PARSER_MODEL",
            "openrouter/openai/gpt-6-luna-pro",
        ),
        max_run_cost_usd=cost_cap,
        min_balance_usd=(
            min_balance_usd
            if min_balance_usd is not None
            else float(os.getenv("NEBULA_MIN_BALANCE_USD", str(DEFAULT_MIN_BALANCE_USD)))
        ),
        runner=runner_name,
        agent_backend=backend,
    )


def has_asknews_credentials() -> bool:
    """Return True if AskNews API credentials are configured in the environment."""
    return bool(
        os.getenv("ASKNEWS_API_KEY")
        or (os.getenv("ASKNEWS_CLIENT_ID") and os.getenv("ASKNEWS_SECRET"))
    )


def on_public_ci() -> bool:
    """True inside GitHub Actions, where the run log of a public repository is public."""
    return os.getenv("GITHUB_ACTIONS") == "true"


def money(value: object) -> str:
    """An account amount for a log line: hidden on public CI logs, plain elsewhere."""
    if not isinstance(value, (int, float)):
        return "n/a"
    return "$(hidden)" if on_public_ci() else f"${value:.2f}"


def balance_for_log(bal: dict, floor: float) -> str:
    """The balance reading for a log line: never the key label, no amounts on public CI."""
    remaining = bal.get("effective_remaining")
    if on_public_ci():
        above = remaining >= floor if isinstance(remaining, (int, float)) else "unknown"
        return f"status={bal.get('status')} above_floor={above}"
    return str({k: v for k, v in bal.items() if k != "label"})


async def check_openrouter_balance(api_key: str | None = None) -> dict[str, float | str | bool | None]:
    """Query OpenRouter's /auth/key and /credits endpoints to inspect true spendable balance."""
    key = (api_key or os.getenv("OPENROUTER_API_KEY") or "").strip()
    if not key:
        return {
            "status": "missing_key",
            "limit": None,
            "limit_remaining": None,
            "account_remaining": None,
            "effective_remaining": None,
            "usage": None,
            "is_free_tier": None,
        }
    headers = {"Authorization": f"Bearer {key}"}
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get("https://openrouter.ai/api/v1/auth/key", headers=headers)
            resp.raise_for_status()
            data = resp.json().get("data", {})

            limit_remaining = data.get("limit_remaining")
            is_free_tier = data.get("is_free_tier")
            account_remaining: float | None = None

            try:
                cred_resp = await client.get("https://openrouter.ai/api/v1/credits", headers=headers)
                if cred_resp.status_code == 200:
                    cdata = cred_resp.json().get("data", {})
                    total_credits = cdata.get("total_credits")
                    total_usage = cdata.get("total_usage")
                    if isinstance(total_credits, (int, float)) and isinstance(total_usage, (int, float)):
                        if total_credits > 0:
                            account_remaining = max(0.0, float(total_credits) - float(total_usage))
                        elif is_free_tier is True:
                            account_remaining = 0.0
            except Exception:
                pass

            candidates = [
                float(x)
                for x in (limit_remaining, account_remaining)
                if isinstance(x, (int, float))
            ]
            effective_remaining = min(candidates) if candidates else None

            return {
                "status": "ok",
                "label": data.get("label"),
                "limit": data.get("limit"),
                "limit_remaining": limit_remaining,
                "account_remaining": account_remaining,
                "effective_remaining": effective_remaining,
                "usage": data.get("usage"),
                "is_free_tier": is_free_tier,
            }
    except Exception as exc:
        return {
            "status": f"error: {type(exc).__name__}",
            "limit": None,
            "limit_remaining": None,
            "account_remaining": None,
            "effective_remaining": None,
            "usage": None,
            "is_free_tier": None,
        }
