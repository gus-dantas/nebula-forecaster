"""How the local machine and the cloud workflow learn that the other one is on.

The time split in ownership.py only works when BOTH runners follow it. Turning the cloud
workflow on is a manual step, so there is a moment when the cloud starts while the local
machine still runs unrestricted. This module closes that moment with one public fact both
sides can read: the list of runs of the forecast workflow on GitHub.

    live run        a run of the workflow titled LIVE_TITLE that was not skipped
    local machine   follows the split while a live run was seen in the last 24 hours;
                    when it cannot read the list and has no fresh memory, it follows the
                    split anyway (safe side: never a double forecast)
    cloud workflow  forecasts only when an earlier live run finished well between
                    90 minutes and 20 hours ago, so the local machine had many checks
                    to notice; its first runs only "arm" and spend nothing

20 h is shorter than 24 h on purpose: the cloud stops trusting an old run before the
local machine forgets it.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime
from typing import Any

import httpx

DEFAULT_REPO = "gus-dantas/nebula-forecaster"
WORKFLOW_FILE = "forecast.yml"
LIVE_TITLE = "Forecast (live)"  # keep equal to run-name in .github/workflows/forecast.yml

ARM_AFTER_MIN = 90.0
ARM_FORGET_MIN = 20 * 60.0
LOCAL_MEMORY_MIN = 24 * 60.0


def _created(run: dict[str, Any]) -> datetime | None:
    raw = str(run.get("created_at") or "")
    try:
        value = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def is_live_run(run: dict[str, Any]) -> bool:
    """A run that could forecast: live title, and not skipped (schedule switch off)."""
    if str(run.get("display_title") or run.get("name") or "") != LIVE_TITLE:
        return False
    return not (run.get("status") == "completed" and run.get("conclusion") == "skipped")


def newest_live_run_at(runs: list[dict[str, Any]], finished_only: bool = False) -> datetime | None:
    """Start time of the newest live cloud run.

    finished_only=True is what the local machine writes to memory: a run that is still
    queued may turn out to be skipped a second later, and must not be remembered for a day.
    """
    times = [
        t
        for run in runs
        if is_live_run(run)
        and (not finished_only or run.get("status") == "completed")
        and (t := _created(run)) is not None
    ]
    return max(times) if times else None


def cloud_armed(
    runs: list[dict[str, Any]], now: datetime, current_run_id: str | int | None = None
) -> tuple[bool, str]:
    """May this cloud run forecast? Needs an earlier, finished, successful live run."""
    ages: list[float] = []
    for run in runs:
        if current_run_id is not None and str(run.get("id")) == str(current_run_id):
            continue
        if not is_live_run(run):
            continue
        if run.get("status") != "completed" or run.get("conclusion") != "success":
            continue
        created = _created(run)
        if created is not None:
            ages.append((now - created).total_seconds() / 60.0)
    good = [a for a in ages if ARM_AFTER_MIN <= a <= ARM_FORGET_MIN]
    if good:
        return True, f"armed: a live cloud run finished {min(good):.0f} min ago"
    young = [a for a in ages if 0 <= a < ARM_AFTER_MIN]
    if young:
        wait = ARM_AFTER_MIN - max(young)
        return False, f"arming: the first live cloud run is {max(young):.0f} min old, {wait:.0f} min to go"
    return False, "arming: this is the first live cloud run in 20 hours; forecasts start in 90 minutes"


def local_must_split(
    newest_live_at: datetime | None, remembered_at: datetime | None, now: datetime, list_was_read: bool
) -> bool:
    """Should the local machine follow the time split right now?"""
    known = [t for t in (newest_live_at, remembered_at) if t is not None]
    if known and (now - max(known)).total_seconds() / 60.0 < LOCAL_MEMORY_MIN:
        return True
    # No live cloud run in memory. Unrestricted only when the list was really read.
    return not list_was_read


def fetch_runs(
    repo: str | None = None, token: str | None = None, per_page: int = 50, timeout: float = 15.0
) -> list[dict[str, Any]] | None:
    """Newest runs of the forecast workflow, or None when GitHub cannot be read."""
    repo = repo or os.getenv("GITHUB_REPOSITORY") or DEFAULT_REPO
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "nebula-forecaster"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    url = f"https://api.github.com/repos/{repo}/actions/workflows/{WORKFLOW_FILE}/runs"
    try:
        resp = httpx.get(url, params={"per_page": str(per_page)}, headers=headers, timeout=timeout)
        if resp.status_code != 200:
            return None
        runs = resp.json().get("workflow_runs")
        return runs if isinstance(runs, list) else None
    except Exception:
        return None


def cloud_armed_now() -> tuple[bool, str]:
    """Read the run list with the workflow's own token and decide. Unreadable means no."""
    runs = fetch_runs(token=os.getenv("GH_TOKEN") or os.getenv("GITHUB_TOKEN"))
    if runs is None:
        return False, "arming: the list of workflow runs could not be read, so no forecast this time"
    return cloud_armed(runs, datetime.now(UTC), os.getenv("GITHUB_RUN_ID"))
