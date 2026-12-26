"""One probability per value, for the agent's number questions with only a few possible values.

"How many typhoons in December?" has perhaps ten possible answers. Six percentiles cannot say
"0: 2%, 1: 53%, 2: 40%, 3: 4%": they put too much between and beyond the values the run believes
in. So the run gives a probability to every value, and to "below" and "above" where the range is
open, and that list becomes the forecast on the question's own grid.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

import numpy as np
from forecasting_tools import DiscreteQuestion, NumericDistribution, NumericQuestion, Percentile

from nebula_forecaster.aggregation import RawOptionList, option_shares
from nebula_forecaster.smooth_curve import ReadyCurve, ready_curve

MAX_VALUES = 25  # with more values the smooth curve through six percentiles does as well
MIN_BEYOND = 0.005  # share kept below and above an open range, also when the run says 0%


def outcome_names(question: NumericQuestion) -> list[str]:
    """Every outcome in order ("Below 28", "Value 28", ..., "Above 35"); empty: ask percentiles."""
    low, high = question.nominal_lower_bound, question.nominal_upper_bound
    count = (question.cdf_size or 0) - 1
    if not isinstance(question, DiscreteQuestion) or question.zero_point is not None:
        return []
    if low is None or high is None or not 2 <= count <= MAX_VALUES:
        return []
    # Step number i of the grid must hold value number i, right in its middle.
    step = (question.upper_bound - question.lower_bound) / count
    middle_of_first, middle_of_last = question.lower_bound + step / 2, question.upper_bound - step / 2
    if not (abs(low - middle_of_first) < 1e-6 * step and abs(high - middle_of_last) < 1e-6 * step):
        return []
    values = [_plain_number(low + i * (high - low) / (count - 1)) for i in range(count)]
    below = [f"Below {values[0]}"] if question.open_lower_bound else []
    above = [f"Above {values[-1]}"] if question.open_upper_bound else []
    return [*below, *(f"Value {v}" for v in values), *above]


def _plain_number(value: float) -> str:
    return np.format_float_positional(round(value, 10) + 0.0, trim="-")


def parsed_shares(raw: RawOptionList, names: Sequence[str], text: str) -> dict[str, float]:
    """The list that the parser model found in a run's `text`, only when it is the run's own list.

    That means: every outcome once and by its exact name, about 100% in all, and at most a tenth
    of it in numbers that the run did not write. Anything else raises. A name is never guessed:
    a bare "6" is as close to "Below 6" as to "Value 6".
    """
    options = raw.predicted_options
    read = [option.option_name.strip().casefold() for option in options]
    if sorted(read) != sorted(name.casefold() for name in names):
        raise ValueError(f"these are not the outcomes of the question: {read}")
    if not all(0 <= option.probability <= 100 for option in options):
        raise ValueError(f"these are not probabilities: {options}")
    shares = dict(zip(read, option_shares(raw), strict=True))
    written = {round(float(number), 6) for number in re.findall(r"\d+(?:\.\d+)?", text)}
    foreign = sum(s for s in shares.values() if not {round(s, 6), round(100 * s, 6)} & written)
    if not 0.9 <= sum(shares.values()) <= 1.1 or foreign > 0.1:
        raise ValueError(f"this is not a list that the run wrote: {shares}")
    return {name: shares[name.casefold()] for name in names}


def value_distribution(shares: Mapping[str, float], question: NumericQuestion) -> ReadyCurve:
    """The forecast that gives every outcome of `outcome_names(question)` its share."""
    given = np.array([shares[name] for name in outcome_names(question)], float)
    if not (np.all(given >= 0) and 0 < given.sum() < np.inf):
        raise ValueError(f"no usable shares: {dict(shares)}")
    given /= given.sum()
    below = max(given[0], MIN_BEYOND) if question.open_lower_bound else 0.0
    above = max(given[-1], MIN_BEYOND) if question.open_upper_bound else 0.0
    inside = given[int(question.open_lower_bound) : len(given) - int(question.open_upper_bound)]
    curve = np.concatenate([[below], below + np.cumsum(inside)])
    return ready_curve(_frame(question), curve / (curve[-1] + above))


def _frame(question: NumericQuestion) -> NumericDistribution:
    """Any forecast on this question: `ready_curve` needs its bounds and its scale, not its shape."""
    width = question.upper_bound - question.lower_bound
    points = [Percentile(value=question.lower_bound + s * width, percentile=p) for p, s in ((0.1, 0.25), (0.9, 0.75))]
    return NumericDistribution.from_question(points, question, standardize_cdf=True)
