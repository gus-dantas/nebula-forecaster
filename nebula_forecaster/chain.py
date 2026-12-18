"""Start the next cloud run, so the cloud does not depend on GitHub's schedule.

GitHub's "schedule" trigger fired only 1 to 5 times a day in this repository while a
question stays open for 3 hours. So each live run of the forecast workflow ends with a
small job that asks GitHub for the next run a few minutes later ("the chain"). The
schedule stays as the way a broken chain starts again.

Rules (all tested in tests/test_chain.py):

    one chain       only the newest live run that is still active asks for a next run.
                    Scheduled runs and a second chain therefore merge into one.
    never a loop    a next run is asked for at least MIN_GAP_S after this run started.
                    The wait normally costs nothing (a wait timer on the "chain-wait"
                    environment). Without that timer this script sleeps instead.
    never a fail    an error here is a warning, not a failed run: the run result must
                    keep meaning "the forecast job went well" (cloud_gate.py reads it).
    one switch      the workflow runs this job only while ENABLE_SCHEDULE is "true".

Standard library only: the job runs this file directly, with no install step.
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from typing import Any

DEFAULT_REPO = "gus-dantas/nebula-forecaster"
DEFAULT_WORKFLOW = "forecast.yml"
LIVE_TITLE = "Forecast (live)"  # keep equal to cloud_gate.LIVE_TITLE and the workflow run-name
MIN_GAP_S = 540.0
MAX_SLEEP_S = 900.0
ACTIVE = {"queued", "in_progress", "waiting", "requested", "pending"}


def _run_id(run: dict[str, Any]) -> int:
    try:
        return int(run.get("id") or 0)
    except (TypeError, ValueError):
        return 0


def _created(run: dict[str, Any] | None) -> datetime | None:
    raw = str((run or {}).get("created_at") or "")
    try:
        value = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def carries_chain(
    runs: list[dict[str, Any]] | None, current_run_id: int, live_title: str = LIVE_TITLE
) -> tuple[bool, str]:
    """Should this run ask for the next one? Only the newest active live run does.

    Run ids grow with time, so "newer" is "larger id". An unreadable list means yes:
    a second chain merges back into one at the next check, a dead chain does not return.
    """
    if runs is None:
        return True, "the run list could not be read, so the chain continues"
    newer = [
        _run_id(run)
        for run in runs
        if _run_id(run) > current_run_id
        and str(run.get("display_title") or run.get("name") or "") == live_title
        and run.get("status") in ACTIVE
    ]
    if newer:
        return False, f"a newer live run ({max(newer)}) is already queued or running and carries the chain"
    return True, "this is the newest live run"


def seconds_to_wait(started_at: datetime | None, now: datetime, min_gap_s: float = MIN_GAP_S) -> float:
    """How long to sleep so the next run starts at least min_gap_s after this one."""
    if started_at is None:
        return min(min_gap_s, MAX_SLEEP_S)
    elapsed = (now - started_at).total_seconds()
    return max(0.0, min(min_gap_s - elapsed, MAX_SLEEP_S))


def _api(method: str, path: str, token: str, body: dict[str, Any] | None = None) -> tuple[int, Any]:
    request = urllib.request.Request(
        f"https://api.github.com{path}",
        method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "User-Agent": "nebula-forecaster",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as response:  # noqa: S310 (fixed https host)
            raw = response.read()
            return response.status, (json.loads(raw) if raw else None)
    except urllib.error.HTTPError as exc:
        return exc.code, None
    except Exception:
        return 0, None


def _with_retries(call: Any, good: set[int], tries: int = 3, pause_s: float = 20.0) -> tuple[int, Any]:
    status, data = 0, None
    for attempt in range(tries):
        status, data = call()
        if status in good:
            break
        if attempt + 1 < tries:
            time.sleep(pause_s)
    return status, data


def main() -> int:
    token = os.getenv("GH_TOKEN") or os.getenv("GITHUB_TOKEN") or ""
    repo = os.getenv("GITHUB_REPOSITORY") or DEFAULT_REPO
    workflow = os.getenv("CHAIN_WORKFLOW") or DEFAULT_WORKFLOW
    live_title = os.getenv("CHAIN_LIVE_TITLE") or LIVE_TITLE
    ref = os.getenv("CHAIN_REF") or "main"
    min_gap_s = float(os.getenv("CHAIN_MIN_GAP_S") or MIN_GAP_S)
    try:
        current = int(os.getenv("GITHUB_RUN_ID") or 0)
    except ValueError:
        current = 0
    if not token or not current:
        print("::warning::chain: no token or run id, so no next run was requested")
        return 0

    status, me = _with_retries(lambda: _api("GET", f"/repos/{repo}/actions/runs/{current}", token), {200})
    wait_s = seconds_to_wait(_created(me) if status == 200 else None, datetime.now(UTC), min_gap_s)
    if wait_s > 0:
        print(f"chain: waiting {wait_s:.0f} s here (the environment wait timer is missing or shorter)")
        time.sleep(wait_s)

    runs_path = f"/repos/{repo}/actions/workflows/{workflow}/runs?per_page=30"
    status, data = _with_retries(lambda: _api("GET", runs_path, token), {200})
    runs = data.get("workflow_runs") if status == 200 and isinstance(data, dict) else None
    go, why = carries_chain(runs if isinstance(runs, list) else None, current, live_title)
    if not go:
        print(f"::notice::chain: no next run requested ({why})")
        return 0

    status, _ = _with_retries(
        lambda: _api("POST", f"/repos/{repo}/actions/workflows/{workflow}/dispatches", token, {"ref": ref}),
        {204},
    )
    if status == 204:
        print(f"::notice::chain: next run requested ({why})")
    else:
        print(f"::warning::chain: the next run could not be requested (HTTP {status}); the schedule restarts it")
    return 0


if __name__ == "__main__":
    sys.exit(main())
