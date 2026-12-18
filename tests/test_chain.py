"""The chain: each live cloud run asks for the next one (nebula_forecaster/chain.py)."""

from __future__ import annotations

import pathlib
from datetime import UTC, datetime, timedelta

from nebula_forecaster import chain, cloud_gate

NOW = datetime(2026, 12, 18, 12, 0, tzinfo=UTC)
WORKFLOW = pathlib.Path(__file__).resolve().parents[1] / ".github" / "workflows" / "forecast.yml"


def _run(run_id: int, status: str = "completed", title: str = chain.LIVE_TITLE, minutes_ago: float = 0) -> dict:
    return {
        "id": run_id,
        "display_title": title,
        "status": status,
        "conclusion": "success" if status == "completed" else None,
        "created_at": (NOW - timedelta(minutes=minutes_ago)).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def test_the_newest_live_run_carries_the_chain() -> None:
    runs = [_run(30, "waiting"), _run(20), _run(10)]
    go, why = chain.carries_chain(runs, 30)
    assert go, why


def test_an_older_run_stops_when_a_newer_live_run_is_active() -> None:
    for status in sorted(chain.ACTIVE):
        go, why = chain.carries_chain([_run(40, status), _run(30, "waiting")], 30)
        assert not go, status
        assert "40" in why


def test_finished_dry_and_older_runs_do_not_stop_the_chain() -> None:
    runs = [
        _run(50, "completed"),  # newer but finished: it already had its turn
        _run(45, "in_progress", title="Forecast (dry run)"),  # a dry run never chains
        _run(44, "in_progress", title="Secrets check"),
        _run(30, "waiting"),
        _run(20, "in_progress"),  # older active run: it will stop itself, not us
    ]
    go, _ = chain.carries_chain(runs, 30)
    assert go


def test_two_chains_merge_into_one_and_never_into_zero() -> None:
    """Whatever the set of active live runs, exactly one of them asks for a next run."""
    for active_ids in ([7], [7, 9], [3, 7, 9], [1, 2, 3, 4, 5]):
        runs = [_run(i, "waiting") for i in active_ids]
        carriers = [i for i in active_ids if chain.carries_chain(runs, i)[0]]
        assert carriers == [max(active_ids)]


def test_an_unreadable_run_list_keeps_the_chain_alive() -> None:
    go, why = chain.carries_chain(None, 30)
    assert go
    assert "could not be read" in why


def test_the_next_run_is_never_asked_for_too_early() -> None:
    gap = chain.MIN_GAP_S
    assert chain.seconds_to_wait(NOW, NOW) == gap  # started this second: wait the whole gap
    assert chain.seconds_to_wait(NOW - timedelta(seconds=200), NOW) == gap - 200
    assert chain.seconds_to_wait(NOW - timedelta(seconds=gap + 1), NOW) == 0  # the timer did the waiting
    assert chain.seconds_to_wait(None, NOW) == gap  # unknown start: wait, never loop
    assert chain.seconds_to_wait(NOW, NOW, min_gap_s=10_000) == chain.MAX_SLEEP_S  # bounded sleep
    assert gap >= 300  # a chain can never be faster than one run every 5 minutes


def test_chain_and_gate_agree_on_the_live_title() -> None:
    assert chain.LIVE_TITLE == cloud_gate.LIVE_TITLE
    assert chain.DEFAULT_WORKFLOW == cloud_gate.WORKFLOW_FILE
    assert chain.DEFAULT_REPO == cloud_gate.DEFAULT_REPO


def test_main_does_nothing_without_a_token(monkeypatch, capsys) -> None:
    called: list[str] = []
    monkeypatch.setattr(chain, "_api", lambda *a, **k: called.append(a[1]) or (0, None))
    assert chain.main() == 0
    assert called == []
    assert "no next run was requested" in capsys.readouterr().out


def _fake_api(calls: list, runs: list[dict], me: dict, dispatch_status: int = 204):
    def api(method: str, path: str, token: str, body=None):
        calls.append((method, path, body))
        if method == "POST":
            return dispatch_status, None
        if "/workflows/" in path:
            return 200, {"workflow_runs": runs}
        return 200, me

    return api


def _chain_env(monkeypatch, run_id: int = 30) -> None:
    monkeypatch.setenv("GH_TOKEN", "t")
    monkeypatch.setenv("GITHUB_RUN_ID", str(run_id))
    monkeypatch.setenv("GITHUB_REPOSITORY", "o/r")
    monkeypatch.setattr(chain.time, "sleep", lambda s: None)


def test_main_requests_exactly_one_next_run_on_main(monkeypatch, capsys) -> None:
    _chain_env(monkeypatch)
    calls: list = []
    old = {"id": 30, "created_at": "2020-01-01T00:00:00Z"}
    monkeypatch.setattr(chain, "_api", _fake_api(calls, [_run(30, "in_progress"), _run(20)], old))
    assert chain.main() == 0
    posts = [c for c in calls if c[0] == "POST"]
    assert posts == [("POST", "/repos/o/r/actions/workflows/forecast.yml/dispatches", {"ref": "main"})]
    assert "next run requested" in capsys.readouterr().out


def test_main_requests_nothing_when_a_newer_run_is_active(monkeypatch, capsys) -> None:
    _chain_env(monkeypatch)
    calls: list = []
    old = {"id": 30, "created_at": "2020-01-01T00:00:00Z"}
    monkeypatch.setattr(chain, "_api", _fake_api(calls, [_run(31, "queued"), _run(30, "in_progress")], old))
    assert chain.main() == 0
    assert [c for c in calls if c[0] == "POST"] == []
    assert "no next run requested" in capsys.readouterr().out


def test_main_sleeps_when_the_run_is_young_and_a_failed_request_is_only_a_warning(monkeypatch, capsys) -> None:
    _chain_env(monkeypatch)
    slept: list[float] = []
    monkeypatch.setattr(chain.time, "sleep", lambda s: slept.append(s))
    calls: list = []
    young = {"id": 30, "created_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")}
    monkeypatch.setattr(chain, "_api", _fake_api(calls, [_run(30, "in_progress")], young, dispatch_status=403))
    assert chain.main() == 0  # never fails the run
    assert slept and chain.MIN_GAP_S - 5 <= slept[0] <= chain.MIN_GAP_S
    assert len([c for c in calls if c[0] == "POST"]) == 3  # retried, then gave up
    out = capsys.readouterr().out
    assert "::warning::chain" in out and "HTTP 403" in out


def test_workflow_wires_the_chain_safely() -> None:
    text = WORKFLOW.read_text()
    job = text.split("\n  chain:\n", 1)[1]
    assert "needs: forecast" in job
    assert "vars.ENABLE_SCHEDULE == 'true'" in job  # one switch turns the chain off
    assert "!inputs.dry_run" in job  # a dry run never starts a chain
    assert "github.event_name != 'push'" in job  # the secrets check never starts a chain
    assert "needs.forecast.outputs.secrets_ok == 'yes'" in job  # no loop of failed runs
    assert "actions: write" in job  # needed to request a run
    assert "environment: chain-wait" in job
    assert "python3 nebula_forecaster/chain.py" in job
    assert "secrets." not in job  # the chain job never sees a bot secret
    # Only the chain job may write; the rest of the workflow stays read-only.
    head = text.split("\n  chain:\n", 1)[0]
    assert "actions: write" not in head
