"""Keep the test suite offline and free: no LLM, balance, or news calls leave the machine."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest
from forecasting_tools import GeneralLlm


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch):
    for var in (
        "OPENROUTER_API_KEY",
        "ASKNEWS_API_KEY",
        "ASKNEWS_CLIENT_ID",
        "ASKNEWS_SECRET",
        # CI sets these; tests must behave the same on a laptop and on GitHub.
        "GITHUB_ACTIONS",
        "GITHUB_TOKEN",
        "GH_TOKEN",
        "GITHUB_RUN_ID",
        "GITHUB_REPOSITORY",
        "NEBULA_RUNNER",
        "NEBULA_AGENT_BACKEND",
        "NEBULA_AGENT_LIVE",
        "NEBULA_AGENT_STATE_DIR",
        "CI",
    ):
        monkeypatch.delenv(var, raising=False)
    blocked = AsyncMock(side_effect=RuntimeError("network disabled in tests"))
    with (
        patch.object(GeneralLlm, "invoke", blocked),
        patch("nebula_forecaster.research.fetch_news_headlines", AsyncMock(return_value="")),
        patch("nebula_forecaster.cloud_gate.fetch_runs", lambda **_: None),
        # No test may start the real `claude` tool (it would use a person's subscription).
        patch("nebula_forecaster.agent_backend.run_cli", blocked),
    ):
        yield
