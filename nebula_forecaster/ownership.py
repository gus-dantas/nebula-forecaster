"""Which runner may forecast a question: the local machine or the cloud workflow.

Two runners share one Metaculus account and one OpenRouter key. They cannot see each
other's locks, so they never work on the same question at the same time. Ownership is
decided by the clock alone, which both runners read from the same Metaculus timestamps:

    question age (minutes)   0 -------- 60 .. 78 ------ 140 .. 155 ---------->
    may START a forecast     [   local   ]    [  cloud  ]      [ local rescue ]
    must have POSTED before            75              153

Tournament questions stay open for 180 minutes. The first slice is the longest because the
local machine runs the agent, which needs minutes a question and works on a few at a time.

The gaps between windows are longer than the slack between the last allowed start and
the post deadline, so a slow run can never post into the other runner's window. Each
runner also re-reads the question right before spending and right before posting, and
skips it when a forecast is already there.

Market Pulse questions stay open for days and are forecast shortly before the moment
their spot score is taken (the close, or an earlier spot scoring time), so the same split
is applied to the minutes left before that moment instead of question age.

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
    local_start_until: float = 60.0
    local_post_until: float = 75.0
    cloud_start_from: float = 78.0
    cloud_start_until: float = 140.0
    cloud_post_until: float = 153.0
    local_rescue_from: float = 155.0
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


def _parse_time(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return _aware(value)
    if not value:
        return None
    try:
        return _aware(datetime.fromisoformat(str(value).replace("Z", "+00:00")))
    except ValueError:
        return None


def deadline_from_times(opened: Any, closes: Any, spot: Any = None, reveal: Any = None) -> datetime | None:
    """The moment the forecast that counts is taken: the spot scoring time, never after the close.

    Bot tournaments and Market Pulse pay on the spot score, which Metaculus reads at
    `spot_scoring_time`, else at the reveal of the community prediction when that is after
    the open, else at the close (Question.get_spot_scoring_time in the Metaculus source).
    On most questions this is the close, but Market Pulse has questions scored days before
    they close: a forecast after that moment costs money and earns nothing.

    Values may be datetimes or ISO strings from the API.
    """
    opened_at, closes_at = _parse_time(opened), _parse_time(closes)
    spot_at = _parse_time(spot)
    if spot_at is None:
        reveal_at = _parse_time(reveal)
        if reveal_at is not None and opened_at is not None and reveal_at > opened_at:
            spot_at = reveal_at
    if spot_at is None:
        return closes_at
    return min(spot_at, closes_at) if closes_at is not None else spot_at


def scoring_deadline(question: Any) -> datetime | None:
    """deadline_from_times for a forecasting-tools question object."""
    api_json = getattr(question, "api_json", None)
    raw = api_json.get("question") if isinstance(api_json, dict) else None
    raw = raw if isinstance(raw, dict) else {}
    return deadline_from_times(
        getattr(question, "open_time", None),
        getattr(question, "close_time", None),
        raw.get("spot_scoring_time"),
        getattr(question, "cp_reveal_time", None) or raw.get("cp_reveal_time"),
    )


def minutes_to_close(question: Any, now: datetime | None = None) -> float | None:
    """Minutes left before the forecast stops counting (see scoring_deadline)."""
    deadline = scoring_deadline(question)
    if deadline is None:
        return None
    return (deadline - (now or utc_now())).total_seconds() / 60.0


def is_market_pulse(question: Any) -> bool:
    slugs = getattr(question, "tournament_slugs", None) or []
    url = str(getattr(question, "page_url", "") or "")
    return any("market-pulse" in str(s).lower() for s in slugs) or "market-pulse" in url.lower()


def is_bot_prize_tournament(slug: str, name: str, bots: str) -> bool:
    """True for a tournament this bot plays: seasonal bot tournament, MiniBench, Market Pulse.

    A bots-only leaderboard is the mark of the seasonal bot tournament whatever it is
    called (past slugs: aibq4, fall-aib-2025, spring-aib-2026, summer-futureeval-2026), so
    a new season is picked up on its first day without a code change.
    """
    slug, name = slug.lower(), name.lower()
    return (
        bots == "bots_only"
        or (("market-pulse" in slug or "market pulse" in name) and bots == "include")
        or "minibench" in slug
        or "minibench" in name
    )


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
