"""Load and validate the pseudonymised tables in ``data/anon/``.

Three tables are read: ratings (pairwise viewing-enjoyment scores), attributes (athlete attribute
scores) and results (competition results). Every loader checks the schema and raises
:class:`SchemaError` on any violation; nothing is silently dropped or filled. Row counts are *not*
hard-coded here (tests check them against the real data), only structural rules and the fixed
athlete set A1-A8.
"""

from __future__ import annotations

import re
from itertools import combinations
from pathlib import Path

import pandas as pd

ANON_DIR: Path = Path(__file__).resolve().parents[2] / "data" / "anon"
ATHLETES: tuple[str, ...] = tuple(f"A{i}" for i in range(1, 9))
ATTRIBUTE_COLUMNS: tuple[str, ...] = (
    "condition",
    "power",
    "endurance",
    "technique",
    "combination",
    "flexibility",
)

AGE_CATEGORIES: frozenset[str] = frozenset({"junior", "u21", "senior"})
RATING_RANGE = (1, 5)

_RATINGS_COLUMNS = ("response_id", "respondent_id", "athlete_a", "athlete_b", "rating")
_ATTRIBUTES_COLUMNS = ("athlete_id", "rater_id", *ATTRIBUTE_COLUMNS)
_RESULTS_COLUMNS = ("athlete_id", "year", "rank", "weight_kg", "age_category")

_ATHLETE_RE = re.compile(r"A\d")
_RESPONDENT_RE = re.compile(r"R\d\d")
_RATER_RE = re.compile(r"E\d\d")
_INT_RE = re.compile(r"-?\d+")
_NUMBER_RE = re.compile(r"-?\d+(\.\d+)?")


class SchemaError(ValueError):
    """A data table does not have the expected shape or contains an invalid value."""


def _athlete_number(athlete: str) -> int:
    return int(athlete[1:])


def pair_id(a: str, b: str) -> str:
    """Order-independent pair id, sorted by athlete number: ``pair_id("A8", "A4") == "A4-A8"``."""
    if a == b:
        raise ValueError(f"a pair needs two different athletes, got {a!r} twice")
    first, second = sorted((a, b), key=_athlete_number)
    return f"{first}-{second}"


def _read(directory: Path | None, name: str, columns: tuple[str, ...]) -> pd.DataFrame:
    path = (ANON_DIR if directory is None else Path(directory)) / name
    if not path.is_file():
        raise SchemaError(f"{name}: file not found at {path}")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    present = list(frame.columns)
    missing = [c for c in columns if c not in present]
    extra = [c for c in present if c not in columns]
    if missing or extra:
        raise SchemaError(f"{name}: columns differ (missing {missing}, unexpected {extra})")
    for column in columns:
        blank = frame[column].str.strip() == ""
        if blank.any():
            row = int(blank.idxmax()) + 2  # +1 header, +1 one-based
            raise SchemaError(f"{name}: empty value in column {column!r} (file line {row})")
    return frame[list(columns)].copy()


def _check_format(frame: pd.DataFrame, name: str, column: str, pattern: re.Pattern[str]) -> None:
    bad = frame.loc[~frame[column].str.fullmatch(pattern), column]
    if not bad.empty:
        raise SchemaError(
            f"{name}: column {column!r} has values not matching {pattern.pattern!r}: "
            f"{sorted(set(bad))[:5]}"
        )


def _to_int(frame: pd.DataFrame, name: str, column: str) -> pd.Series:
    bad = frame.loc[~frame[column].str.fullmatch(_INT_RE), column]
    if not bad.empty:
        raise SchemaError(f"{name}: column {column!r} must be integers, got {sorted(set(bad))[:5]}")
    return frame[column].astype("int64")


def _check_known_athletes(frame: pd.DataFrame, name: str, column: str) -> None:
    _check_format(frame, name, column, _ATHLETE_RE)
    unknown = sorted(set(frame[column]) - set(ATHLETES))
    if unknown:
        raise SchemaError(f"{name}: unknown athlete ids in {column!r}: {unknown}")


def _check_score_range(series: pd.Series, name: str, column: str) -> None:
    low, high = RATING_RANGE
    bad = series[(series < low) | (series > high)]
    if not bad.empty:
        raise SchemaError(
            f"{name}: column {column!r} must be in {low}..{high}, got {sorted(set(bad))[:5]}"
        )


def load_ratings(directory: Path | None = None) -> pd.DataFrame:
    """Load ``ratings.csv``; athlete_a/athlete_b are put in canonical (lower number first) order."""
    name = "ratings.csv"
    frame = _read(directory, name, _RATINGS_COLUMNS)
    frame["response_id"] = _to_int(frame, name, "response_id")
    frame["rating"] = _to_int(frame, name, "rating")
    _check_format(frame, name, "respondent_id", _RESPONDENT_RE)
    _check_known_athletes(frame, name, "athlete_a")
    _check_known_athletes(frame, name, "athlete_b")
    _check_score_range(frame["rating"], name, "rating")

    if (frame["athlete_a"] == frame["athlete_b"]).any():
        raise SchemaError(f"{name}: a row pairs an athlete with themselves")

    swap = frame["athlete_a"].map(_athlete_number) > frame["athlete_b"].map(_athlete_number)
    frame.loc[swap, ["athlete_a", "athlete_b"]] = frame.loc[swap, ["athlete_b", "athlete_a"]].values
    frame["pair_id"] = frame["athlete_a"] + "-" + frame["athlete_b"]

    owners = frame.groupby("response_id")["respondent_id"].nunique()
    shared = owners[owners > 1]
    if not shared.empty:
        raise SchemaError(
            f"{name}: response_id belongs to more than one respondent_id: {list(shared.index)[:5]}"
        )

    expected = {pair_id(a, b) for a, b in combinations(ATHLETES, 2)}
    for response_id, group in frame.groupby("response_id"):
        pairs = group["pair_id"]
        if pairs.duplicated().any() or set(pairs) != expected:
            raise SchemaError(
                f"{name}: response_id {response_id} must contain each of the "
                f"{len(expected)} pairs exactly once (got {len(pairs)} rows, "
                f"{pairs.nunique()} distinct pairs)"
            )

    ordered = ["response_id", "respondent_id", "athlete_a", "athlete_b", "pair_id", "rating"]
    return frame[ordered].reset_index(drop=True)


def load_attributes(directory: Path | None = None) -> pd.DataFrame:
    """Load ``attributes.csv``: one row per (athlete, rater) with six 1-5 attribute scores."""
    name = "attributes.csv"
    frame = _read(directory, name, _ATTRIBUTES_COLUMNS)
    _check_known_athletes(frame, name, "athlete_id")
    _check_format(frame, name, "rater_id", _RATER_RE)
    for column in ATTRIBUTE_COLUMNS:
        frame[column] = _to_int(frame, name, column)
        _check_score_range(frame[column], name, column)
    duplicated = frame.duplicated(["athlete_id", "rater_id"], keep=False)
    if duplicated.any():
        sample = frame.loc[duplicated, ["athlete_id", "rater_id"]].drop_duplicates()
        raise SchemaError(
            f"{name}: duplicate (athlete_id, rater_id): {sample.values.tolist()[:5]}"
        )
    return frame.reset_index(drop=True)


def load_results(directory: Path | None = None) -> pd.DataFrame:
    """Load ``results.csv``: competition rank, weight class and age category per athlete-year."""
    name = "results.csv"
    frame = _read(directory, name, _RESULTS_COLUMNS)
    _check_known_athletes(frame, name, "athlete_id")
    frame["year"] = _to_int(frame, name, "year")
    frame["rank"] = _to_int(frame, name, "rank")
    if (frame["rank"] < 1).any():
        raise SchemaError(f"{name}: column 'rank' must be >= 1")
    bad = frame.loc[~frame["weight_kg"].str.fullmatch(_NUMBER_RE), "weight_kg"]
    if not bad.empty:
        raise SchemaError(f"{name}: column 'weight_kg' must be numeric, got {sorted(set(bad))[:5]}")
    frame["weight_kg"] = frame["weight_kg"].astype("float64")
    if (frame["weight_kg"] <= 0).any():
        raise SchemaError(f"{name}: column 'weight_kg' must be positive")
    unknown = sorted(set(frame["age_category"]) - AGE_CATEGORIES)
    if unknown:
        raise SchemaError(
            f"{name}: unknown age_category values {unknown}; allowed {sorted(AGE_CATEGORIES)}"
        )
    if frame.duplicated(["athlete_id", "year"]).any():
        raise SchemaError(f"{name}: duplicate (athlete_id, year) rows")
    return frame.reset_index(drop=True)


def pair_summary(ratings: pd.DataFrame) -> pd.DataFrame:
    """One row per pair, sorted by pair_id: n, mean, std (ddof=1) and median of the ratings."""
    grouped = ratings.groupby(["pair_id", "athlete_a", "athlete_b"], sort=True)["rating"]
    summary = grouped.agg(
        n="count", mean="mean", std=lambda s: s.std(ddof=1), median="median"
    ).reset_index()
    summary["n"] = summary["n"].astype("int64")
    return summary.sort_values("pair_id").reset_index(drop=True)


def first_response_only(ratings: pd.DataFrame) -> pd.DataFrame:
    """Keep only each respondent's lowest-numbered response (sensitivity analysis, plan K-5)."""
    first = ratings.groupby("respondent_id")["response_id"].transform("min")
    return ratings.loc[ratings["response_id"] == first].reset_index(drop=True)
