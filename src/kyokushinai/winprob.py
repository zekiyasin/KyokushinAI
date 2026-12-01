"""Assumed match win probabilities (plan K-7). THIS IS AN ASSUMPTION, NOT A FITTED MODEL.

There is no match-outcome data in this project: nobody recorded who beat whom among the eight
athletes. The bracket objective nevertheless needs ``p(a beats b)`` to know which matches are
likely to be played in later rounds, so a functional form is *chosen*, not estimated:

    p(a beats b) = 1 / (1 + exp(-k * (s_a - s_b)))

a logistic (Bradley-Terry) model on a strength score ``s``. For the real athletes ``s`` is
``overall`` from :func:`kyokushinai.features.athlete_table`: the mean of the six attribute means
given by the attribute raters (E01-E10). ``k`` (per unit of ``overall``, a 1-5 scale) sets how
decisive a strength gap is: ``k = 0`` makes every match a coin flip; large ``k`` makes the
stronger athlete (almost) always win. ``k`` cannot be estimated from the data, so analyses are
run for the fixed grid :data:`K_VALUES` = (0, 1, 2, 5) with :data:`K_MAIN` = 2 as the headline
row; these values were fixed before any run (plan K-7).

What is NOT claimed: these numbers are not real win probabilities, are not validated against any
fight result, and the attribute ratings were not collected to predict winners. Every result built
on them is conditional on this assumption and must be reported across ``K_VALUES``.

Why this assumption drives the bracket results: ``overall`` is the subjective judgement of ten
raters, not a measured fighting record, and athletes rated strong also tend to be the athletes
whose matches the survey rated more enjoyable. With larger ``k`` those "attractive" athletes are
assumed to advance more often, so later rounds contain more enjoyable pairs and even the score of
a random bracket rises. The optimal bracket and its gain over a random bracket are therefore to a
large degree a product of this win assumption, not only of the survey. Scores computed with
different ``k`` describe different assumed tournaments and are not comparable with each other
(compare brackets within one ``k``). ``k = 0`` uses no strength information at all.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from kyokushinai.data import load_attributes, load_results
from kyokushinai.features import athlete_table

K_VALUES: tuple[float, ...] = (0.0, 1.0, 2.0, 5.0)
K_MAIN: float = 2.0


def win_matrix(strength: pd.Series, k: float) -> pd.DataFrame:
    """Assumed win-probability matrix ``W`` with ``W.loc[a, b] = p(a beats b)``.

    Index and columns are ``strength.index`` (same order). Off the diagonal ``W + W.T == 1``
    exactly (the lower triangle is computed as one minus the upper one); the diagonal is NaN
    (an athlete never meets themselves). ``k`` must be finite and >= 0. Numerically stable for
    any ``k`` (no overflow at large ``k * gap``).
    """
    if not isinstance(strength, pd.Series):
        raise TypeError("strength must be a pandas Series indexed by athlete id")
    if len(strength) == 0:
        raise ValueError("strength is empty")
    if strength.index.has_duplicates:
        raise ValueError("strength index has duplicate athlete ids")
    if not (isinstance(k, int | float) and math.isfinite(k) and k >= 0):
        raise ValueError(f"k must be a finite number >= 0, got {k!r}")
    values = strength.to_numpy(dtype="float64")
    if not np.isfinite(values).all():
        raise ValueError("strength contains missing or non-finite values")

    gap = values[:, None] - values[None, :]
    # logistic(x) == 0.5 * (1 + tanh(x / 2)), which never overflows.
    upper = 0.5 * (1.0 + np.tanh(0.5 * float(k) * gap))
    n = len(values)
    rows, cols = np.triu_indices(n, 1)
    out = np.full((n, n), np.nan)
    out[rows, cols] = upper[rows, cols]
    out[cols, rows] = 1.0 - upper[rows, cols]
    index = pd.Index(strength.index, name="athlete_id")
    return pd.DataFrame(out, index=index, columns=index.copy())


def real_strength(directory: Path | None = None) -> pd.Series:
    """Strength of the real athletes: ``overall`` from ``data/anon`` (or ``directory``)."""
    table = athlete_table(load_attributes(directory), load_results(directory))
    return table["overall"].astype("float64")
