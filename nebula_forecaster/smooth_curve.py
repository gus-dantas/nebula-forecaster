"""A smooth curve through a run's six percentiles, for the agent's number questions.

The library joins the six points with straight lines and spreads each outer 10% evenly: from
p10 (or p90) to the end of the range, or, where that end is open, half of it up to there and
half outside. A run that is sure of a narrow band loses points that way. Here the points are
joined by a monotone curve (PCHIP) on the log-odds scale, and each tail goes on falling at the
speed of the outer steps. Where the range is open, at least 2% stays outside of it.

Measured on 1,925 public bot forecasts (83 questions, 2025): +2.6 to +3.2 points a question when
the outcome was inside the range, +0.9 over all (95%: -2.0 to +3.9). On our own 20: +2.5.

Any failure falls back to the library's straight lines, so no forecast is lost to the curve.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
from forecasting_tools import NumericDistribution, NumericQuestion, Percentile

logger = logging.getLogger(__name__)

MIN_OUTSIDE = 0.02  # share of the forecast that stays outside each open end of the range
MIN_STEP = 6e-5  # share in every step of the range; the library refuses a curve with less than 5e-5
MIN_GAP = 1e-4  # of the range, between two percentiles
MIN_INSIDE = 0.01  # with less than this inside the range the straight lines stay


class ReadyCurve(NumericDistribution):
    """A forecast whose declared points already are the curve on the question's own grid."""

    def get_cdf(self) -> list[Percentile]:
        return list(self.declared_percentiles)


def smooth_distribution(percentiles: Sequence[Percentile], question: NumericQuestion) -> NumericDistribution:
    """The six percentiles of a run as a smooth forecast; straight lines when that fails."""
    plain = NumericDistribution.from_question(list(percentiles), question, standardize_cdf=True)
    try:
        return _smooth(plain)
    except Exception as exc:  # noqa: BLE001 - the curve is an extra, the forecast is not
        logger.warning("Smooth curve failed, straight lines used: %s", str(exc)[:300])
        return plain


def _smooth(plain: NumericDistribution) -> ReadyCurve:
    size = plain.cdf_size or 201
    points = plain.declared_percentiles
    # Places on the question's own scale: 0 is the lower end of the range, 1 the upper one.
    places = [plain._nominal_location_to_cdf_location(p.value) for p in points]
    if not np.all(np.isfinite(places)):
        raise ValueError("a percentile has no place on the question's scale")
    grid = np.linspace(0.0, 1.0, size)
    open_low, open_high = plain.open_lower_bound, plain.open_upper_bound
    shares = smooth_shares([p.percentile for p in points], places, grid, open_low, open_high)
    inside = float(shares[-1] - shares[0])
    if not inside >= MIN_INSIDE:  # also true for a "not a number"
        raise ValueError(f"only {inside:.1%} of the forecast is inside the range")
    return ready_curve(plain, keep_outside(shares, open_low, open_high))


def ready_curve(plain: NumericDistribution, shares: np.ndarray) -> ReadyCurve:
    """`shares` at the grid points, brought under Metaculus' floor and step cap by the library."""
    size = len(shares)
    low = 0.01 if plain.open_lower_bound else 0.0
    high = 0.99 if plain.open_upper_bound else 1.0
    # The library's floor is 1% spread over all steps; with 200 steps or more that is too thin.
    even = max(0.0, (MIN_STEP * (size - 1) - 0.01) / 0.96)
    curve = (1.0 - even) * np.asarray(shares, float) + even * np.linspace(low, high, size)
    final = plain._standardize_cdf(curve.tolist())
    return ReadyCurve(
        declared_percentiles=[
            Percentile(value=plain._cdf_location_to_nominal_location(i / (size - 1)), percentile=share)
            for i, share in enumerate(final)
        ],
        open_upper_bound=plain.open_upper_bound,
        open_lower_bound=plain.open_lower_bound,
        upper_bound=plain.upper_bound,
        lower_bound=plain.lower_bound,
        zero_point=plain.zero_point,
        cdf_size=size,
        standardize_cdf=False,
    )


def ready_mix(mixed: NumericDistribution) -> NumericDistribution:
    """The mix of the runs, read straight from the grid it lies on.

    The library would first move every value that sits close to a closed end. On a finished curve
    that halves the first steps (or the last ones), just where a result such as "0" lies.
    """
    try:
        shares = np.array([p.percentile for p in mixed.declared_percentiles], float)
        if len(shares) != (mixed.cdf_size or 201):
            raise ValueError(f"{len(shares)} points for a grid of {mixed.cdf_size}")
        return ready_curve(mixed, shares)
    except Exception as exc:  # noqa: BLE001 - the library's own path still works
        logger.warning("The mix goes through the library's own path: %s", str(exc)[:300])
        return mixed


def keep_outside(shares: np.ndarray, open_low: bool, open_high: bool) -> np.ndarray:
    """At least MIN_OUTSIDE outside each open end; everything else shrinks alike to make room."""
    below, above = float(shares[0]), 1.0 - float(shares[-1])
    more_below = max(MIN_OUTSIDE - below, 0.0) if open_low else 0.0
    more_above = max(MIN_OUTSIDE - above, 0.0) if open_high else 0.0
    return (shares + more_below) / (1.0 + more_below + more_above)


def smooth_shares(
    shares: Sequence[float], places: Sequence[float], grid: np.ndarray, open_low: bool, open_high: bool
) -> np.ndarray:
    """The share of the forecast up to each grid point, from a few (share, place) points."""
    p = np.asarray(shares, float)
    t = np.array(places, float)
    for i in range(1, len(t)):
        t[i] = max(t[i], t[i - 1] + MIN_GAP)
    y = np.log(p) - np.log1p(-p)
    slopes = _pchip_slopes(t, y)
    # A tail falls at the speed of the outer step or of the two outer steps, the slower of them.
    k = 2 if len(p) >= 4 else 1
    slope_low = min((y[1] - y[0]) / (t[1] - t[0]), (y[k] - y[0]) / (t[k] - t[0]))
    slope_high = min((y[-1] - y[-2]) / (t[-1] - t[-2]), (y[-1] - y[-1 - k]) / (t[-1] - t[-1 - k]))

    def share_at(q: np.ndarray) -> np.ndarray:
        logit = np.where(
            q < t[0],
            y[0] - slope_low * (t[0] - q),
            np.where(q > t[-1], y[-1] + slope_high * (q - t[-1]), _hermite(t, y, slopes, q)),
        )
        return 1.0 / (1.0 + np.exp(-np.clip(logit, -500.0, 500.0)))

    result = share_at(grid)
    # Nothing lies beyond a closed end: the tail is stretched to reach 0 (or 1) right there.
    if not open_low:
        if t[0] > 0.0:
            at_end = float(share_at(np.array([0.0]))[0])
            tail = grid < t[0]
            result[tail] = p[0] * (result[tail] - at_end) / (p[0] - at_end)
        result[0] = 0.0
    if not open_high:
        if t[-1] < 1.0:
            at_end = 1.0 - float(share_at(np.array([1.0]))[0])
            tail, rest = grid > t[-1], 1.0 - p[-1]
            result[tail] = 1.0 - rest * ((1.0 - result[tail]) - at_end) / (rest - at_end)
        result[-1] = 1.0
    return np.maximum.accumulate(np.clip(result, 0.0, 1.0))


def _pchip_slopes(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Slopes of a monotone cubic through the points (Fritsch-Carlson, as in scipy)."""
    h = np.diff(x)
    d = np.diff(y) / h
    if len(x) == 2:
        return np.array([d[0], d[0]])
    slopes = np.zeros(len(x))
    for i in range(1, len(x) - 1):
        if d[i - 1] * d[i] > 0:
            w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
            slopes[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])
    slopes[0] = _end_slope(h[0], h[1], d[0], d[1])
    slopes[-1] = _end_slope(h[-1], h[-2], d[-1], d[-2])
    return slopes


def _end_slope(h0: float, h1: float, d0: float, d1: float) -> float:
    slope = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
    if slope * d0 <= 0:
        return 0.0
    if d0 * d1 <= 0 and abs(slope) > 3 * abs(d0):
        return 3 * d0
    return slope


def _hermite(x: np.ndarray, y: np.ndarray, slopes: np.ndarray, q: np.ndarray) -> np.ndarray:
    i = np.clip(np.searchsorted(x, q, side="right") - 1, 0, len(x) - 2)
    h = x[i + 1] - x[i]
    s = np.clip((q - x[i]) / h, 0.0, 1.0)
    return (
        (1 + 2 * s) * (1 - s) ** 2 * y[i]
        + s * (1 - s) ** 2 * h * slopes[i]
        + s * s * (3 - 2 * s) * y[i + 1]
        + s * s * (s - 1) * h * slopes[i + 1]
    )
