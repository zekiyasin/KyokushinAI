"""Symmetric pair features built only from athlete side information.

Inputs are the attribute scores (athlete x rater) and the competition results. The survey scores
that serve as the prediction target are never touched here, so the features cannot leak the target.

Every pair feature is a symmetric function of the two athletes (absolute difference and sum), so
``pair_features(t, [(a, b)])`` and ``pair_features(t, [(b, a)])`` are identical, index included.

``age_category`` from the results table is deliberately not used as a feature (out of scope).
"""

from __future__ import annotations

from collections.abc import Iterable
from itertools import combinations

import pandas as pd

from kyokushinai.data import ATTRIBUTE_COLUMNS, pair_id

RESULT_COLUMNS: tuple[str, ...] = ("best_rank", "mean_rank", "n_results")
ATHLETE_COLUMNS: tuple[str, ...] = (
    *ATTRIBUTE_COLUMNS,
    "overall",
    "weight_kg",
    *RESULT_COLUMNS,
)


def _group(columns: Iterable[str]) -> tuple[str, ...]:
    return tuple(f"{c}_{suffix}" for c in columns for suffix in ("absdiff", "sum"))


FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "attributes": _group(ATTRIBUTE_COLUMNS),
    "overall": _group(("overall",)),
    "weight": _group(("weight_kg",)),
    "results": _group(RESULT_COLUMNS),
}


def athlete_table(attributes: pd.DataFrame, results: pd.DataFrame) -> pd.DataFrame:
    """Per-athlete table indexed by ``athlete_id``.

    Columns (in order): the six attribute means over raters, ``overall`` (mean of those six),
    ``weight_kg`` (weight class in the athlete's latest year), ``best_rank`` (smallest rank),
    ``mean_rank`` and ``n_results``. Raises ``ValueError`` if the athlete sets of the two tables
    differ or the number of rater rows differs between athletes.
    """
    for name, frame, needed in (
        ("attributes", attributes, ("athlete_id", *ATTRIBUTE_COLUMNS)),
        ("results", results, ("athlete_id", "year", "rank", "weight_kg")),
    ):
        missing = [c for c in needed if c not in frame.columns]
        if missing:
            raise ValueError(f"{name}: missing columns {missing}")

    table = attributes.groupby("athlete_id")[list(ATTRIBUTE_COLUMNS)].mean()
    table["overall"] = table[list(ATTRIBUTE_COLUMNS)].mean(axis=1)

    only_attr = sorted(set(attributes["athlete_id"]) - set(results["athlete_id"]))
    only_res = sorted(set(results["athlete_id"]) - set(attributes["athlete_id"]))
    if only_attr or only_res:
        raise ValueError(
            f"athlete sets differ: only in attributes {only_attr}, only in results {only_res}"
        )
    per_athlete = attributes.groupby("athlete_id").size()
    if per_athlete.nunique() != 1:
        raise ValueError(f"unbalanced attributes: rater rows per athlete {per_athlete.to_dict()}")

    ordered = results.sort_values(["athlete_id", "year"])
    grouped = ordered.groupby("athlete_id")
    table["weight_kg"] = grouped["weight_kg"].last().astype("float64")
    table["best_rank"] = grouped["rank"].min().astype("float64")
    table["mean_rank"] = grouped["rank"].mean()
    table["n_results"] = grouped["rank"].size().astype("float64")

    table = table[list(ATHLETE_COLUMNS)]
    if table.isna().any().any():
        raise ValueError("athlete_table produced missing values")
    table.index.name = "athlete_id"
    return table


def pair_features(
    athletes: pd.DataFrame, pairs: Iterable[tuple[str, str]] | None = None
) -> pd.DataFrame:
    """Symmetric features per pair, indexed by canonical ``pair_id``.

    For each numeric column ``c`` of ``athletes``: ``c_absdiff`` = |c_a - c_b| and
    ``c_sum`` = c_a + c_b. With ``pairs=None`` all unordered pairs are produced, sorted by pair_id.
    """
    if pairs is None:
        pairs = combinations(athletes.index, 2)
    keyed: dict[str, tuple[str, str]] = {}
    for a, b in pairs:
        for athlete in (a, b):
            if athlete not in athletes.index:
                raise ValueError(f"unknown athlete {athlete!r}")
        key = pair_id(a, b)  # rejects a == b
        if key in keyed:
            raise ValueError(f"duplicate pair {key!r} in pairs")
        keyed[key] = (a, b)
    ids = sorted(keyed)
    first = athletes.loc[[keyed[i][0] for i in ids]].to_numpy(dtype="float64")
    second = athletes.loc[[keyed[i][1] for i in ids]].to_numpy(dtype="float64")
    out = pd.DataFrame(index=pd.Index(ids, name="pair_id"))
    for j, column in enumerate(athletes.columns):
        out[f"{column}_absdiff"] = abs(first[:, j] - second[:, j])
        out[f"{column}_sum"] = first[:, j] + second[:, j]
    return out
