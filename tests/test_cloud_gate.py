"""The handshake that keeps the local machine and the cloud workflow from overlapping."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, patch

import pytest

import main
from nebula_forecaster import cloud_gate
from nebula_forecaster.cloud_gate import (
    ARM_AFTER_MIN,
    LIVE_TITLE,
    cloud_armed,
    is_live_run,
    local_must_split,
    newest_live_run_at,
)
from nebula_forecaster.config import balance_for_log, money

NOW = datetime(2026, 12, 18, 12, 0, tzinfo=UTC)


def _run(
    minutes_ago: float,
    conclusion: str | None = "success",
    title: str = LIVE_TITLE,
    status: str = "completed",
    run_id: int = 1,
) -> dict:
    created = NOW - timedelta(minutes=minutes_ago)
    return {
        "id": run_id,
        "display_title": title,
        "status": status,
        "conclusion": conclusion,
        "created_at": created.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def test_skipped_and_dry_runs_are_not_live() -> None:
    assert is_live_run(_run(5))
    assert is_live_run(_run(5, conclusion=None, status="in_progress"))
    assert not is_live_run(_run(5, conclusion="skipped"))
    assert not is_live_run(_run(5, title="Forecast (dry run)"))
    assert not is_live_run(_run(5, title="Secrets check"))


def test_workflow_file_uses_the_same_live_title() -> None:
    from pathlib import Path

    text = (Path(main.__file__).parent / ".github" / "workflows" / "forecast.yml").read_text()
    assert f"'{LIVE_TITLE}'" in text
    assert "--runner cloud" in text


def test_cloud_does_not_forecast_on_its_first_runs() -> None:
    assert cloud_armed([], NOW)[0] is False
    # Only skipped runs so far (schedule switch was off): still the first live run.
    assert cloud_armed([_run(300, conclusion="skipped"), _run(200, conclusion="skipped")], NOW)[0] is False
    # The current run never arms itself.
    assert cloud_armed([_run(0, conclusion=None, status="in_progress", run_id=7)], NOW, 7)[0] is False
    # A live run 30 minutes ago: too young.
    armed, why = cloud_armed([_run(30)], NOW)
    assert armed is False and "60 min to go" in why
    # A failed or unfinished earlier run does not arm.
    assert cloud_armed([_run(120, conclusion="failure")], NOW)[0] is False
    assert cloud_armed([_run(120, conclusion=None, status="in_progress")], NOW)[0] is False


def test_cloud_forecasts_after_the_arming_time_and_forgets_old_runs() -> None:
    assert cloud_armed([_run(ARM_AFTER_MIN)], NOW)[0] is True
    assert cloud_armed([_run(15, run_id=2), _run(95, run_id=1)], NOW, 3)[0] is True
    assert cloud_armed([_run(19 * 60)], NOW)[0] is True
    assert cloud_armed([_run(21 * 60)], NOW)[0] is False


def test_local_splits_while_a_live_cloud_run_is_in_memory() -> None:
    fresh = NOW - timedelta(minutes=10)
    old = NOW - timedelta(hours=25)
    # List read, nothing live, nothing remembered: unrestricted (today's behaviour).
    assert local_must_split(None, None, NOW, list_was_read=True) is False
    assert local_must_split(None, old, NOW, list_was_read=True) is False
    # A live run seen now or remembered from the last 24 hours: follow the split.
    assert local_must_split(fresh, None, NOW, list_was_read=True) is True
    assert local_must_split(None, fresh, NOW, list_was_read=False) is True
    # GitHub unreadable and no fresh memory: follow the split (never a double).
    assert local_must_split(None, None, NOW, list_was_read=False) is True
    assert local_must_split(None, old, NOW, list_was_read=False) is True


def test_whenever_the_cloud_is_armed_the_local_machine_already_splits() -> None:
    """The core promise, for every age of the newest finished live run."""
    for minutes in range(0, 26 * 60, 7):
        runs = [_run(minutes)]
        armed, _ = cloud_armed(runs, NOW)
        if armed:
            seen = newest_live_run_at(runs, finished_only=True)
            # Even if GitHub is unreadable now, the local memory of that run is fresh.
            assert local_must_split(None, seen, NOW, list_was_read=False) is True
            assert local_must_split(seen, None, NOW, list_was_read=True) is True


def test_local_memory_ignores_a_run_that_is_still_queued() -> None:
    queued = [_run(0, conclusion=None, status="queued")]
    assert newest_live_run_at(queued) is not None
    assert newest_live_run_at(queued, finished_only=True) is None


def test_unreadable_run_list_means_no_cloud_forecast(monkeypatch) -> None:
    monkeypatch.setattr(cloud_gate, "fetch_runs", lambda **_: None)
    assert cloud_gate.cloud_armed_now()[0] is False


@pytest.mark.asyncio
async def test_cloud_run_that_is_not_armed_spends_nothing(monkeypatch, capsys) -> None:
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("METACULUS_TOKEN", "x")
    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    balance = AsyncMock(return_value={"status": "ok", "effective_remaining": 100.0})
    args = argparse.Namespace(
        check_balance=False,
        dry_run=False,
        claims_only=False,
        profile="eco",
        max_cost_usd=None,
        min_balance_usd=15.5,
        runner="cloud",
    )
    with (
        patch.object(main, "cloud_armed_now", lambda: (False, "arming: test")),
        patch.object(main, "check_openrouter_balance", balance),
        patch.object(main, "NebulaForecaster", side_effect=AssertionError("must not build the bot")),
    ):
        assert await main._run(args) == 0
    balance.assert_not_awaited()
    assert "::notice::runner=cloud forecasts=0 (arming: test)" in capsys.readouterr().out


def test_public_ci_logs_hide_account_amounts_and_the_key_label(monkeypatch) -> None:
    bal = {"status": "ok", "label": "sk-or-v1-abc...xyz", "effective_remaining": 54.68, "limit": 130}
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    assert money(54.678) == "$54.68"
    local = balance_for_log(bal, 15.5)
    assert "sk-or" not in local and "54.68" in local
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    assert money(54.678) == "$(hidden)"
    public = balance_for_log(bal, 15.5)
    assert public == "status=ok above_floor=True"
