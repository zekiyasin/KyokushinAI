"""Inter-rater agreement on the pairwise viewing-enjoyment ratings (plan item f1-02).

Question answered here: how much do the raters agree about a pair's enjoyment score, i.e. how
reliable is a pair's *mean* rating, and hence how much of the variation between pairs can any
model hope to explain (the "noise ceiling")?

Layout: a matrix with one row per pair (28) and one column per rater. The main analysis treats
every ``response_id`` as its own column (45 columns); the sensitivity analysis keeps only each
respondent's first response (42 columns, :func:`kyokushinai.data.first_response_only`).

What each number answers
------------------------
* ICC(2,1): reliability of **one** rater's score (two-way random effects, absolute agreement).
  "If I ask one new rater, how much of the variance of his score is between-pair signal?"
* ICC(2,k): reliability of the **mean of k raters** under absolute agreement: it also counts
  differences in how high each rater scores overall as noise. It answers "would a *different*
  panel of k raters reproduce the same level of the pair means?".
* ICC(3,1), ICC(3,k): consistency instead of absolute agreement, raters treated as fixed (the
  rater main effect is removed). ICC(3,k) answers "how reliably does *this* panel's mean rank and
  space the pairs?". When every pair is scored by the same panel, as in the evaluation protocols
  (athlete-out / pair-out), the rater main effect is a constant shift of all pair means, so
  ICC(3,k) is the form that fits the reliability of the pair-mean target; ICC(2,k) is the
  absolute-agreement version.
* An ICC is a variance ratio. It is not an MAE baseline and not an attainable R^2 for a model.
  ``*_k`` holds only for the mean of the full panel (all columns); a participant-grouped test
  split has a target that is the mean of far fewer raters, to which these numbers do not apply.
* Krippendorff's alpha: chance-corrected agreement, ``1 - observed / expected disagreement``;
  per-rater scale (single-rater reliability, like ICC(2,1)/ICC(3,1)); ``interval`` uses squared
  differences, ``ordinal`` the ordinal metric of Krippendorff (2011).

Caveats: 28 pairs and the 8 athletes are shared by all pairs (pairs are not independent), and the
raters are a convenience sample; intervals come from a respondent-cluster jackknife (see
:func:`jackknife_se`), which removes all columns of one respondent at a time because several
responses from one respondent (K-5) are not independent raters.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable

import numpy as np
import pandas as pd

from kyokushinai.data import first_response_only, load_ratings

LEVELS = ("interval", "ordinal")
Z95 = 1.959964


def rating_matrix(ratings: pd.DataFrame) -> pd.DataFrame:
    """Pivot long ratings to a pairs x responses matrix (rows ``pair_id``, columns ``response_id``).

    Raises ``ValueError`` on a missing or duplicated cell instead of filling it.
    """
    required = {"response_id", "pair_id", "rating"}
    if not required <= set(ratings.columns):
        raise ValueError(f"ratings must have columns {sorted(required)}")
    if ratings.duplicated(["pair_id", "response_id"]).any():
        raise ValueError("duplicate (pair_id, response_id) cells")
    matrix = ratings.pivot(index="pair_id", columns="response_id", values="rating")
    matrix = matrix.sort_index().sort_index(axis=1)
    if matrix.isna().any().any():
        raise ValueError("rating matrix has missing cells")
    return matrix.astype("float64")


def _as_array(matrix: pd.DataFrame | np.ndarray) -> np.ndarray:
    array = np.asarray(matrix, dtype="float64")
    if array.ndim != 2:
        raise ValueError("matrix must be 2-dimensional (targets x raters)")
    if np.isnan(array).any():
        raise ValueError("matrix has missing cells")
    return array


def icc(matrix: pd.DataFrame | np.ndarray) -> dict[str, float]:
    """Two-way ANOVA intraclass correlations (Shrout & Fleiss, 1979) for targets x raters.

    Returns ``icc2_1`` / ``icc2_k`` (random raters, absolute agreement), ``icc3_1`` / ``icc3_k``
    (fixed raters, consistency), the mean squares ``msr`` (targets), ``msc`` (raters), ``mse``
    (residual), and ``n_targets`` / ``n_raters``. ``*_k`` is the reliability of the mean of all
    ``n_raters`` columns, ``*_1`` that of a single rater.
    """
    x = _as_array(matrix)
    n, k = x.shape
    if n < 2 or k < 2:
        raise ValueError("ICC needs at least 2 targets and 2 raters")
    grand = x.mean()
    row_means = x.mean(axis=1)
    col_means = x.mean(axis=0)
    ss_rows = k * np.sum((row_means - grand) ** 2)
    ss_cols = n * np.sum((col_means - grand) ** 2)
    ss_total = np.sum((x - grand) ** 2)
    ss_err = ss_total - ss_rows - ss_cols
    msr = ss_rows / (n - 1)
    msc = ss_cols / (k - 1)
    mse = ss_err / ((n - 1) * (k - 1))
    return {
        "icc2_1": float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)),
        "icc2_k": float((msr - mse) / (msr + (msc - mse) / n)),
        "icc3_1": float((msr - mse) / (msr + (k - 1) * mse)),
        "icc3_k": float((msr - mse) / msr),
        "msr": float(msr),
        "msc": float(msc),
        "mse": float(mse),
        "n_targets": n,
        "n_raters": k,
    }


def krippendorff_alpha(matrix: pd.DataFrame | np.ndarray, level: str = "interval") -> float:
    """Krippendorff's alpha for a complete targets x raters matrix (single-rater scale).

    ``alpha = 1 - D_o / D_e`` from the coincidence matrix; 1 = perfect agreement, 0 = chance level,
    negative = systematic disagreement. ``level`` is ``"interval"`` (squared difference) or
    ``"ordinal"`` (squared sum of category frequencies between the two values, minus half of the
    end categories). Returns ``nan`` if all values are identical (expected disagreement is 0).
    """
    if level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}, got {level!r}")
    x = _as_array(matrix)
    n_units, m = x.shape
    if m < 2:
        raise ValueError("alpha needs at least 2 raters")
    categories, codes = np.unique(x, return_inverse=True)
    codes = codes.reshape(x.shape)
    n_cat = len(categories)
    # Coincidence matrix: every ordered pair of values within a unit, weight 1 / (m - 1).
    coincidence = np.zeros((n_cat, n_cat))
    for row in codes:
        counts = np.bincount(row, minlength=n_cat).astype("float64")
        coincidence += (np.outer(counts, counts) - np.diag(counts)) / (m - 1)
    totals = coincidence.sum(axis=1)
    n = totals.sum()
    if level == "interval":
        delta2 = (categories[:, None] - categories[None, :]) ** 2
    else:
        cum = np.cumsum(totals)
        # sum of totals for categories c..k inclusive, minus half of the two end categories
        below = np.concatenate(([0.0], cum[:-1]))
        span = np.where(
            np.arange(n_cat)[:, None] <= np.arange(n_cat)[None, :],
            cum[None, :] - below[:, None],
            cum[:, None] - below[None, :],
        )
        delta2 = (span - (totals[:, None] + totals[None, :]) / 2) ** 2
        np.fill_diagonal(delta2, 0.0)
    d_obs = np.sum(coincidence * delta2) / n
    d_exp = np.sum(np.outer(totals, totals) * delta2) / (n * (n - 1))
    if d_exp == 0:
        return float("nan")
    return float(1.0 - d_obs / d_exp)


def respondent_groups(ratings: pd.DataFrame) -> np.ndarray:
    """Respondent id of every column of ``rating_matrix(ratings)`` (same column order)."""
    matrix = rating_matrix(ratings)
    owner = ratings.drop_duplicates("response_id").set_index("response_id")["respondent_id"]
    return owner.loc[matrix.columns].to_numpy()


def jackknife_se(
    matrix: pd.DataFrame | np.ndarray,
    statistic: Callable[[np.ndarray], float],
    groups: np.ndarray | list,
) -> float:
    """Delete-one-respondent (cluster) jackknife standard error of ``statistic``.

    ``groups[j]`` is the respondent that owns column ``j``. For each distinct respondent all of
    his or her columns are removed together and ``statistic`` is recomputed on the rest; with
    ``g`` respondents and leave-one-out values ``t_i``,
    ``SE = sqrt((g - 1) / g * sum((t_i - mean(t))**2))``. Deterministic, no seed.

    Why not a bootstrap over columns with replacement: a duplicated column agrees perfectly with
    its own copy, so resampled matrices look artificially more reliable and the interval is biased
    upwards. Dropping whole respondents also respects that one respondent's several responses are
    not independent raters.

    Limits: the interval ``estimate +- 1.959964 * SE`` (normal approximation) covers only
    uncertainty from the finite rater sample; the 28 pairs are held fixed. The normal
    approximation is rough for ~40 clusters and for a statistic bounded at 1. ``ICC(*,k)`` depends
    on the number of columns k, which shrinks by the removed respondent's columns (one to three)
    in each leave-one-out matrix; the resulting SE is slightly inflated for ``*_k`` measures.
    """
    x = _as_array(matrix)
    labels = np.asarray(groups)
    if labels.shape != (x.shape[1],):
        raise ValueError("groups must have one entry per matrix column")
    unique = list(dict.fromkeys(labels.tolist()))
    g = len(unique)
    if g < 3:
        raise ValueError("jackknife needs at least 3 respondents")
    values = np.array([statistic(x[:, labels != u]) for u in unique])
    if not np.isfinite(values).all():
        raise ValueError("non-finite leave-one-respondent statistic")
    return float(np.sqrt((g - 1) / g * np.sum((values - values.mean()) ** 2)))


def summarize(ratings: pd.DataFrame) -> pd.DataFrame:
    """Agreement table: ``measure, value, se, lower, upper, n_pairs, n_raters, n_respondents``.

    ``se`` is the respondent-cluster jackknife SE (:func:`jackknife_se`); ``lower`` / ``upper`` are
    ``value -/+ 1.959964 * se`` (95 % normal approximation, rater-sampling uncertainty only).
    """
    array = rating_matrix(ratings).to_numpy()
    groups = respondent_groups(ratings)
    point = icc(array)
    measures: list[tuple[str, float, Callable[[np.ndarray], float]]] = [
        (name, point[key], (lambda m, key=key: icc(m)[key]))
        for name, key in (
            ("ICC(2,1)", "icc2_1"),
            ("ICC(2,k)", "icc2_k"),
            ("ICC(3,1)", "icc3_1"),
            ("ICC(3,k)", "icc3_k"),
        )
    ]
    for lvl in LEVELS:
        measures.append(
            (
                f"alpha_{lvl}",
                krippendorff_alpha(array, lvl),
                (lambda m, lvl=lvl: krippendorff_alpha(m, lvl)),
            )
        )
    rows = []
    for name, value, func in measures:
        se = jackknife_se(array, func, groups)
        rows.append(
            {
                "measure": name,
                "value": value,
                "se": se,
                "lower": value - Z95 * se,
                "upper": value + Z95 * se,
                "n_pairs": array.shape[0],
                "n_raters": array.shape[1],
                "n_respondents": len(set(groups.tolist())),
            }
        )
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Inter-rater agreement on pair ratings.")
    parser.parse_args(argv)
    ratings = load_ratings()
    with pd.option_context("display.width", 120, "display.float_format", "{:.4f}".format):
        print("Intervals: respondent-cluster jackknife SE, normal 95 % (deterministic).")
        print("\nMain analysis (all responses, each response_id = one rater column):")
        print(summarize(ratings).to_string(index=False))
        print("\nSensitivity (first response per respondent only):")
        first = first_response_only(ratings)
        print(summarize(first).to_string(index=False))


if __name__ == "__main__":
    main()
