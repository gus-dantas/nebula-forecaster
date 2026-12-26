"""Proper-scoring-rule aggregation, canonical option re-keying, and regex fallback parsers."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from datetime import UTC, datetime

import numpy as np
from forecasting_tools import (
    DateQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    Percentile,
    PredictedOption,
    PredictedOptionList,
)
from pydantic import BaseModel


class RawOption(BaseModel):
    """Option probability as written by a model, before any sum validation."""

    option_name: str
    probability: float


class RawOptionList(BaseModel):
    """Lenient twin of PredictedOptionList: no 'sum must be ~1' validator.

    forecasting_tools rejects lists whose probabilities sum outside [0.99, 1.01], which
    dropped whole ensemble members over rounding (e.g. a sum of 0.83). We parse into this
    model and let canonicalize_option_list renormalize instead.
    """

    predicted_options: list[RawOption]


def _shares(values: Sequence[float], percent_signs: Sequence[bool] | None = None) -> list[float]:
    """The numbers of one list of probabilities as shares of 1.

    A list may mix the notations (0.5, 0.3, 20), and a bare 1 can be 1% or 100% (96, 3, 1). So the
    list is read twice, each number by itself and all of it in percent, and the reading that adds
    up closest to 1 counts.
    """
    signs = percent_signs or [False] * len(values)
    by_itself = [v / 100.0 if sign or v > 1.0 else v for v, sign in zip(values, signs, strict=True)]
    in_percent = [v / 100.0 for v in values]
    readings = [[max(0.0, min(1.0, v)) for v in reading] for reading in (by_itself, in_percent)]
    return min(readings, key=lambda shares: abs(sum(shares) - 1.0))


def option_shares(raw_list: RawOptionList | PredictedOptionList) -> list[float]:
    """The parsed probabilities of a list as shares of 1 (e.g. 35 -> 0.35)."""
    return _shares([float(item.probability) for item in raw_list.predicted_options])


def raw_option_sum(raw_list: RawOptionList | PredictedOptionList) -> float:
    """Sum of parsed probabilities after converting percent-style values (e.g. 35 -> 0.35)."""
    return sum(option_shares(raw_list))


def _logit(p: float) -> float:
    p_safe = max(1e-6, min(1.0 - 1e-6, p))
    return math.log(p_safe / (1.0 - p_safe))


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def aggregate_binary(
    probabilities: Sequence[float],
    weights: Sequence[float] | None = None,
    clip_min: float = 0.01,
    clip_max: float = 0.99,
    logit_blend: float = 0.5,
    trim_extremes: bool = True,
) -> float:
    """Aggregate binary probabilities with a trimmed linear/log-odds blend.

    With 4+ members the single lowest and single highest forecast (in log-odds) are
    dropped first, like the Q4'24 winner's "drop the most extreme runs" rule, so one
    confused member cannot drag the pool. No extremizing is applied.

    Pure linear pooling under-reacts when models agree strongly; pure log-odds pooling
    can over-react if a single model outputs an extreme tail. A 50/50 blend of weighted
    linear pool and weighted log-odds pool balances consensus sharpness with log-score
    safety, followed by strict probability clipping.
    """
    if not probabilities:
        raise ValueError("Cannot aggregate empty binary probability list.")

    probs = [max(clip_min, min(clip_max, float(p))) for p in probabilities]
    if weights is None or len(weights) != len(probs):
        w = [1.0] * len(probs)
    else:
        w = [max(0.0, float(x)) for x in weights]
        if sum(w) <= 0:
            w = [1.0] * len(probs)

    if trim_extremes and len(probs) >= 4:
        order = sorted(range(len(probs)), key=lambda i: probs[i])
        keep = sorted(order[1:-1])
        probs = [probs[i] for i in keep]
        w = [w[i] for i in keep]
        if sum(w) <= 0:
            w = [1.0] * len(probs)

    w_sum = sum(w)
    norm_w = [x / w_sum for x in w]

    linear_pool = sum(wi * pi for wi, pi in zip(norm_w, probs))
    logit_pool = _sigmoid(sum(wi * _logit(pi) for wi, pi in zip(norm_w, probs)))
    blended = (1.0 - logit_blend) * linear_pool + logit_blend * logit_pool
    return max(clip_min, min(clip_max, blended))


def _normalize_label(label: str) -> str:
    cleaned = re.sub(r"^(option|choice)\s*[a-z0-9]*\s*[:\-\.\)]\s*", "", label.strip(), flags=re.I)
    cleaned = re.sub(r"[^a-z0-9]+", " ", cleaned.lower()).strip()
    return cleaned


def canonicalize_option_list(
    raw_list: PredictedOptionList | RawOptionList,
    canonical_options: Sequence[str],
    prob_floor: float = 0.005,
) -> PredictedOptionList:
    """Re-key LLM-parsed option names strictly onto server-owned canonical option strings."""
    if not canonical_options:
        raise ValueError("canonical_options must be non-empty.")

    mapped: dict[str, float] = {opt: 0.0 for opt in canonical_options}
    norm_to_canonical = {_normalize_label(opt): opt for opt in canonical_options}
    lower_to_canonical = {opt.strip().lower(): opt for opt in canonical_options}

    unmatched_mass = 0.0
    matched_any = False

    for item, p in zip(raw_list.predicted_options, option_shares(raw_list)):
        name = item.option_name.strip()
        target: str | None = None
        if name in mapped:
            target = name
        elif name.lower() in lower_to_canonical:
            target = lower_to_canonical[name.lower()]
        elif _normalize_label(name) in norm_to_canonical:
            target = norm_to_canonical[_normalize_label(name)]
        else:
            # Token overlap match for slightly paraphrased option labels
            name_tokens = set(_normalize_label(name).split())
            best_opt: str | None = None
            best_score = 0.0
            for norm_opt, canon in norm_to_canonical.items():
                opt_tokens = set(norm_opt.split())
                if not opt_tokens or not name_tokens:
                    continue
                score = len(name_tokens & opt_tokens) / len(name_tokens | opt_tokens)
                if score > best_score and score >= 0.5:
                    best_score = score
                    best_opt = canon
            target = best_opt

        if target is not None:
            mapped[target] += p
            matched_any = True
        else:
            unmatched_mass += p

    n = len(canonical_options)
    if not matched_any or sum(mapped.values()) <= 0:
        uniform = 1.0 / n
        return PredictedOptionList(
            predicted_options=[
                PredictedOption(option_name=opt, probability=uniform)
                for opt in canonical_options
            ]
        )

    if unmatched_mass > 0:
        for opt in canonical_options:
            mapped[opt] += unmatched_mass / n

    # Apply safety floor so no option hits 0.0 (-inf log loss) and normalize to 1.0
    effective_floor = min(prob_floor, 0.5 / n)
    total = sum(mapped.values())
    floored = {
        opt: max(effective_floor, mapped[opt] / total) for opt in canonical_options
    }
    norm_total = sum(floored.values())
    return PredictedOptionList(
        predicted_options=[
            PredictedOption(option_name=opt, probability=floored[opt] / norm_total)
            for opt in canonical_options
        ]
    )


def aggregate_multiple_choice(
    predictions: Sequence[PredictedOptionList],
    question: MultipleChoiceQuestion,
    weights: Sequence[float] | None = None,
    prob_floor: float = 0.005,
    log_pool_blend: float = 0.35,
) -> PredictedOptionList:
    """Aggregate canonicalized multiple-choice distributions across ensemble members."""
    if not predictions:
        raise ValueError("Cannot aggregate empty multiple-choice predictions.")

    canonical = list(question.options)
    cleaned = [canonicalize_option_list(p, canonical, prob_floor=prob_floor) for p in predictions]

    if weights is None or len(weights) != len(cleaned):
        w = [1.0] * len(cleaned)
    else:
        w = [max(0.0, float(x)) for x in weights]
        if sum(w) <= 0:
            w = [1.0] * len(cleaned)
    w_sum = sum(w)
    norm_w = [x / w_sum for x in w]

    linear_probs: dict[str, float] = {}
    geo_probs: dict[str, float] = {}
    for opt in canonical:
        vals = [
            next(o.probability for o in member.predicted_options if o.option_name == opt)
            for member in cleaned
        ]
        linear_probs[opt] = sum(wi * vi for wi, vi in zip(norm_w, vals))
        geo_probs[opt] = math.exp(sum(wi * math.log(max(1e-6, vi)) for wi, vi in zip(norm_w, vals)))

    geo_sum = sum(geo_probs.values()) or 1.0
    geo_probs = {k: v / geo_sum for k, v in geo_probs.items()}

    blended: dict[str, float] = {}
    effective_floor = min(prob_floor, 0.5 / len(canonical))
    for opt in canonical:
        p = (1.0 - log_pool_blend) * linear_probs[opt] + log_pool_blend * geo_probs[opt]
        blended[opt] = max(effective_floor, p)

    total = sum(blended.values())
    return PredictedOptionList(
        predicted_options=[
            PredictedOption(option_name=opt, probability=blended[opt] / total)
            for opt in canonical
        ]
    )


def clamp_percentiles_to_question(
    percentiles: Sequence[Percentile],
    question: NumericQuestion | DateQuestion,
) -> list[Percentile]:
    """Clamp raw LLM percentiles into forecasting_tools' valid bound envelope while staying strictly increasing."""
    if not percentiles:
        return []

    if isinstance(question, DateQuestion):
        lower = float(question.lower_bound.timestamp())
        upper = float(question.upper_bound.timestamp())
    else:
        lower = float(
            question.nominal_lower_bound
            if question.nominal_lower_bound is not None
            else question.lower_bound
        )
        upper = float(
            question.nominal_upper_bound
            if question.nominal_upper_bound is not None
            else question.upper_bound
        )

    span = max(upper - lower, 1e-6)
    min_allowed = lower - 1.75 * span if question.open_lower_bound else lower
    max_allowed = upper + 1.75 * span if question.open_upper_bound else upper

    ordered = sorted(percentiles, key=lambda p: p.percentile)
    vals = [max(min_allowed, min(max_allowed, float(p.value))) for p in ordered]

    # forecasting_tools requires at least one percentile within [lower - 0.25*span, upper + 0.25*span]
    wiggle_low = lower - 0.20 * span if question.open_lower_bound else lower
    wiggle_high = upper + 0.20 * span if question.open_upper_bound else upper
    if not any(wiggle_low <= v <= wiggle_high for v in vals):
        if vals[0] > wiggle_high:
            vals[0] = wiggle_high
        elif vals[-1] < wiggle_low:
            vals[-1] = wiggle_low

    # Enforce strict monotonicity inside [min_allowed, max_allowed]
    step = max(span * 1e-4, 1e-5)
    for i in range(1, len(vals)):
        if vals[i] <= vals[i - 1]:
            vals[i] = min(max_allowed, vals[i - 1] + step)
    # Backward pass if clamping compressed the top edge
    for i in range(len(vals) - 2, -1, -1):
        if vals[i] >= vals[i + 1]:
            vals[i] = max(min_allowed, vals[i + 1] - step)

    return [
        Percentile(percentile=float(p.percentile), value=float(v))
        for p, v in zip(ordered, vals)
    ]


def aggregate_numeric_cdfs(
    predictions: Sequence[NumericDistribution],
    question: NumericQuestion | DateQuestion,
    weights: Sequence[float] | None = None,
    tail_humility_weight: float = 0.015,
) -> NumericDistribution:
    """Pointwise weighted mean of member CDFs with tail-humility uniform mixing.

    Under log/peer scoring, taking the pointwise mean of predictive CDFs corresponds to a
    mixture of predictive densities (preserving disagreement uncertainty across labs),
    whereas taking the median artificially sharpens tails and destroys variance.
    Adding a small uniform tail-humility component prevents catastrophic log-loss on shocks.
    For DateQuestions, humility mass is placed only on recent/future dates rather than distant past dates.
    """
    if not predictions:
        raise ValueError("Cannot aggregate empty numeric distributions.")

    cdfs = [pred.get_cdf() for pred in predictions]
    x_axis = [pt.value for pt in cdfs[0]]
    n_points = len(x_axis)

    for cdf in cdfs[1:]:
        if len(cdf) != n_points:
            raise ValueError("CDF grids do not have matching lengths.")

    if weights is None or len(weights) != len(cdfs):
        w = np.ones(len(cdfs), dtype=float)
    else:
        w = np.array([max(0.0, float(x)) for x in weights], dtype=float)
        if w.sum() <= 0:
            w = np.ones(len(cdfs), dtype=float)
    w = w / w.sum()

    matrix = np.array([[pt.percentile for pt in cdf] for cdf in cdfs], dtype=float)
    mean_cdf = np.tensordot(w, matrix, axes=(0, 0))

    # Build a smooth uniform-on-grid tail-humility CDF respecting open/closed bounds
    low_edge = 0.01 if question.open_lower_bound else 0.0
    high_edge = 0.99 if question.open_upper_bound else 1.0
    if isinstance(question, DateQuestion):
        # Avoid allocating uniform humility mass to distant past dates that cannot resolve
        recent_floor_ts = datetime.now(UTC).timestamp() - 14.0 * 86400.0
        x_arr = np.array(x_axis, dtype=float)
        future_indices = np.where(x_arr >= recent_floor_ts)[0]
        if len(future_indices) >= 2 and int(future_indices[0]) > 0:
            start_idx = int(future_indices[0])
            uniform_cdf = np.zeros(n_points, dtype=float)
            uniform_cdf[start_idx:] = np.linspace(low_edge, high_edge, n_points - start_idx)
        else:
            uniform_cdf = np.linspace(low_edge, high_edge, n_points)
    else:
        uniform_cdf = np.linspace(low_edge, high_edge, n_points)

    alpha = max(0.0, min(0.25, float(tail_humility_weight)))
    mixed_cdf = (1.0 - alpha) * mean_cdf + alpha * uniform_cdf

    # Enforce strict bounds and non-decreasing monotonicity
    if not question.open_lower_bound:
        mixed_cdf[0] = 0.0
    if not question.open_upper_bound:
        mixed_cdf[-1] = 1.0
    mixed_cdf = np.clip(mixed_cdf, 0.0, 1.0)
    mixed_cdf = np.maximum.accumulate(mixed_cdf)

    percentile_objs = [
        Percentile(value=float(x), percentile=float(p))
        for x, p in zip(x_axis, mixed_cdf.tolist())
    ]
    return NumericDistribution.from_question(percentile_objs, question, standardize_cdf=True)


_PROBABILITY = re.compile(r"probability[\s*_]*[:=][\s*_~<>]*(\d+(?:\.\d+)?)\s*(%?)", flags=re.IGNORECASE)
_ONLY_A_PERCENTAGE = re.compile(r"[\s*_`>#~-]*(\d+(?:\.\d+)?)\s*(%)[\s*_`.]*")


def fallback_parse_binary(text: str) -> float | None:
    """Deterministic regex fallback if the structured-output parser LLM fails.

    Reads the last "Probability: 7%", or a last line that holds nothing but a percentage. Any other
    figure belongs to the reasoning, so the result is None and the caller asks for the answer again.
    """
    matches = _PROBABILITY.findall(text)
    if not matches:
        last_line = text.strip().rpartition("\n")[2]
        matches = [m.groups() for m in [_ONLY_A_PERCENTAGE.fullmatch(last_line)] if m]
    if not matches:
        return None
    number, percent = matches[-1]
    val = float(number)
    if val == 1.0 and not percent:
        return None  # 1% or 100%
    if percent or val > 1.0:  # "1%" is 0.01, "0.3" is 0.3
        val /= 100.0
    return max(0.01, min(0.99, val)) if val <= 1.0 else None


_PCT_LABEL = (
    r"(?:percentile\s*(\d{1,2}(?:\.\d+)?)(?:st|nd|rd|th)?"
    r"|p\s?(\d{1,2})"
    r"|(\d{1,2})(?:st|nd|rd|th)\s*percentile)"
)
_NUMBER = r"([-+\u2212]?\s?\$?\s?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?)"
_NUMERIC_LINE = re.compile(
    rf"{_PCT_LABEL}\s*[*_]*\s*(?:[:=]|is|-|\u2013|\u2014)\s*[*_]*\s*~?\s*{_NUMBER}",
    flags=re.IGNORECASE,
)


def _to_float(raw: str) -> float:
    cleaned = raw.replace("\u2212", "-").replace("$", "").replace(",", "").replace(" ", "")
    return float(cleaned)


def fallback_parse_numeric_percentiles(text: str) -> list[Percentile] | None:
    """Deterministic regex fallback for numeric percentile blocks.

    Accepts the requested "Percentile 10: 1,200" plus common drift such as markdown
    bold ("**Percentile 10:** 1200"), "P10 = 1200", "10th percentile: $1,200",
    unicode minus signs and scientific notation. The LAST block in the text wins.
    """
    found: dict[float, float] = {}
    for m in _NUMERIC_LINE.finditer(text):
        pct_str = m.group(1) or m.group(2) or m.group(3)
        try:
            pct = float(pct_str)
            val = _to_float(m.group(4))
        except (TypeError, ValueError):
            continue
        if pct > 1.0:
            pct /= 100.0
        if 0.0 < pct < 1.0 and math.isfinite(val):
            found[pct] = val

    if len(found) < 3:
        return None

    ordered = sorted(found.items(), key=lambda kv: kv[0])
    # Ensure non-decreasing values with tiny epsilon jitter if ties occur
    percentiles: list[Percentile] = []
    last_val: float | None = None
    for pct, val in ordered:
        if last_val is not None and val <= last_val:
            step = max(abs(last_val) * 1e-4, 1e-4)
            val = last_val + step
        percentiles.append(Percentile(percentile=pct, value=val))
        last_val = val
    return percentiles


def fallback_parse_date_percentiles(text: str) -> list[Percentile] | None:
    """Deterministic regex fallback for ISO date percentile blocks."""
    pattern = re.compile(
        r"Percentile\s*(\d+(?:\.\d+)?)(?:st|nd|rd|th)?\s*[*_]*\s*[:=\-]\s*[*_]*\s*"
        r"(\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}(?::\d{2})?Z?)?)",
        flags=re.IGNORECASE,
    )
    found: dict[float, float] = {}
    for pct_str, date_str in pattern.findall(text):
        pct = float(pct_str)
        if pct > 1.0:
            pct /= 100.0
        try:
            iso = date_str.rstrip("Z")
            if "T" in iso and iso.count(":") == 1:
                iso += ":00"
            if "T" in iso:
                dt = datetime.fromisoformat(iso).replace(tzinfo=UTC)
            else:
                dt = datetime.fromisoformat(f"{iso}T00:00:00").replace(tzinfo=UTC)
        except ValueError:
            continue
        if 0.0 < pct < 1.0:
            found[pct] = dt.timestamp()

    if len(found) < 3:
        return None

    ordered = sorted(found.items(), key=lambda kv: kv[0])
    percentiles: list[Percentile] = []
    last_ts: float | None = None
    for pct, ts in ordered:
        if last_ts is not None and ts <= last_ts:
            ts = last_ts + 3600.0
        percentiles.append(Percentile(percentile=pct, value=ts))
        last_ts = ts
    return percentiles


def fallback_parse_multiple_choice(
    text: str, canonical_options: Sequence[str]
) -> PredictedOptionList | None:
    """Deterministic regex fallback for multiple-choice probability blocks."""
    found: list[tuple[str, float, bool]] = []
    for opt in canonical_options:
        escaped = re.escape(opt)
        m = re.findall(
            rf"{escaped}\s*[*_\"']*\s*[:=\-\u2013]\s*[*_]*\s*(\d+(?:\.\d+)?)\s*(%?)",
            text,
            flags=re.IGNORECASE,
        )
        if m:
            number, percent = m[-1]
            found.append((opt, float(number), bool(percent)))
    if len(found) < max(2, len(canonical_options) // 2):
        return None
    names, numbers, percent_signs = zip(*found, strict=True)
    shares = _shares(numbers, percent_signs)
    if not 0.5 <= sum(shares) <= 1.5:
        return None
    raw = RawOptionList(
        predicted_options=[RawOption(option_name=n, probability=s) for n, s in zip(names, shares, strict=True)]
    )
    return canonicalize_option_list(raw, canonical_options)
