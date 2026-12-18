"""Which runner may forecast a question: the local machine or the cloud workflow.

Two runners share one Metaculus account and one OpenRouter key. They cannot see each
other's locks, so they never work on the same question at the same time. Ownership is
decided by the clock alone, which both runners read from the same Metaculus timestamps:

    question age (minutes)   0 ---- 30 .. 40 ---------- 125 .. 140 ---------->
    may START a forecast     [ local ]    [    cloud     ]      [ local rescue ]
    must have POSTED before        38                  138

The gaps between windows are longer than the slack between the last allowed start and
the post deadline, so a slow run can never post into the other runner's window. Each
runner also re-reads the question right before spending and right before posting, and
skips it when a forecast is already there.

Market Pulse questions stay open for days and are forecast shortly before they close,
so the same split is applied to minutes left before the close instead of question age.

Runner "any" (manual runs, dry runs, tests) is not restricted.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

Runner = Literal["any", "local", "cloud"]
RUNNERS: tuple[str, ...] = ("any", "local", "cloud")


@dataclass(frozen=True)
class RunnerWindows:
    """Minutes. Keep scripts/check_metaculus_open.py (OpenBot routine) in sync."""

    # Regular questions: split by minutes since the question opened.
    local_start_until: float = 30.0
    local_post_until: float = 38.0
    cloud_start_from: float = 40.0
    cloud_start_until: float = 125.0
    cloud_post_until: float = 138.0
    local_rescue_from: float = 140.0
    # Market Pulse: split by minutes left before the close (forecast window is the last 12 h).
    mp_local_start_above: float = 420.0
    mp_local_post_above: float = 405.0
    mp_cloud_start_at_most: float = 390.0
    mp_cloud_start_above: float = 180.0
    mp_cloud_post_above: float = 165.0
    mp_local_rescue_at_most: float = 150.0


DEFAULT_WINDOWS = RunnerWindows()


def utc_now() -> datetime:
    """The clock both runners split on (one place, so tests can move it)."""
    return datetime.now(UTC)


def _aware(value: Any) -> datetime | None:
    if not isinstance(value, datetime):
        return None
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def minutes_since_open(question: Any, now: datetime | None = None) -> float | None:
    opened = _aware(getattr(question, "open_time", None))
    if opened is None:
        return None
    return ((now or utc_now()) - opened).total_seconds() / 60.0


def minutes_to_close(question: Any, now: datetime | None = None) -> float | None:
    closes = _aware(getattr(question, "close_time", None))
    if closes is None:
        return None
    return (closes - (now or utc_now())).total_seconds() / 60.0


def is_market_pulse(question: Any) -> bool:
    slugs = getattr(question, "tournament_slugs", None) or []
    url = str(getattr(question, "page_url", "") or "")
    return any("market-pulse" in str(s).lower() for s in slugs) or "market-pulse" in url.lower()


def may_start(
    runner: str,
    age_min: float | None,
    to_close_min: float | None = None,
    market_pulse: bool = False,
    windows: RunnerWindows = DEFAULT_WINDOWS,
) -> bool:
    """True when this runner is allowed to begin (and pay for) a forecast now."""
    if runner == "any":
        return True
    w = windows
    if market_pulse:
        if to_close_min is None:
            return runner == "local"
        if runner == "local":
            return to_close_min > w.mp_local_start_above or to_close_min <= w.mp_local_rescue_at_most
        return w.mp_cloud_start_above < to_close_min <= w.mp_cloud_start_at_most
    if age_min is None:
        # No open time to split on: one fixed owner, so the two can still never overlap.
        return runner == "local"
    if runner == "local":
        return age_min < w.local_start_until or age_min >= w.local_rescue_from
    return w.cloud_start_from <= age_min < w.cloud_start_until


def may_post(
    runner: str,
    age_min: float | None,
    to_close_min: float | None = None,
    market_pulse: bool = False,
    windows: RunnerWindows = DEFAULT_WINDOWS,
    started_age_min: float | None = None,
    started_to_close_min: float | None = None,
) -> bool:
    """True when a forecast this runner started may still be published now.

    With the start values given, a run must publish inside the slice it started in: a
    local run that began in the first slice and ran for hours may not publish in the
    rescue slice, after the cloud had its turn.
    """
    if runner == "any":
        return True
    w = windows
    if market_pulse:
        if to_close_min is None:
            return runner == "local"
        if runner == "local":
            first_slice = to_close_min > w.mp_local_post_above
            if started_to_close_min is not None and started_to_close_min > w.mp_local_rescue_at_most:
                return first_slice
            return first_slice or to_close_min <= w.mp_local_rescue_at_most
        return w.mp_cloud_post_above < to_close_min <= w.mp_cloud_start_at_most
    if age_min is None:
        return runner == "local"
    if runner == "local":
        first_slice = age_min < w.local_post_until
        if started_age_min is not None and started_age_min < w.local_rescue_from:
            return first_slice
        return first_slice or age_min >= w.local_rescue_from
    return w.cloud_start_from <= age_min < w.cloud_post_until


def owner_now(
    age_min: float | None,
    to_close_min: float | None = None,
    market_pulse: bool = False,
    windows: RunnerWindows = DEFAULT_WINDOWS,
) -> str:
    """"local", "cloud" or "nobody" (inside a gap) for a question at this moment."""
    if may_start("local", age_min, to_close_min, market_pulse, windows):
        return "local"
    if may_start("cloud", age_min, to_close_min, market_pulse, windows):
        return "cloud"
    return "nobody"
