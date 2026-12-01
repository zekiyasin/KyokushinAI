"""kyokushinai.data: real-data shape checks plus schema violations on small synthetic tables."""

from itertools import combinations
from pathlib import Path

import pandas as pd
import pytest

from kyokushinai import data
from kyokushinai.data import (
    ATHLETES,
    ATTRIBUTE_COLUMNS,
    SchemaError,
    first_response_only,
    load_attributes,
    load_ratings,
    load_results,
    pair_id,
    pair_summary,
)

REAL = data.ANON_DIR
needs_real = pytest.mark.skipif(not REAL.exists(), reason="data/anon not generated yet")

PAIRS = list(combinations(ATHLETES, 2))


# --- real data -------------------------------------------------------------------------------


@needs_real
def test_real_ratings():
    ratings = load_ratings()
    assert len(ratings) == 1260
    assert list(ratings.columns) == [
        "response_id",
        "respondent_id",
        "athlete_a",
        "athlete_b",
        "pair_id",
        "rating",
    ]
    assert ratings["response_id"].dtype.kind == "i"
    assert ratings["rating"].dtype.kind == "i"
    assert ratings["response_id"].nunique() == 45
    assert ratings["pair_id"].nunique() == 28
    assert (ratings.groupby("pair_id").size() == 45).all()
    low = ratings["athlete_a"].str[1:].astype(int)
    high = ratings["athlete_b"].str[1:].astype(int)
    assert (low < high).all()


@needs_real
def test_real_attributes_and_results():
    attributes = load_attributes()
    assert len(attributes) == 80
    assert all(attributes[c].dtype.kind == "i" for c in ATTRIBUTE_COLUMNS)
    results = load_results()
    assert len(results) == 18
    assert results["year"].dtype.kind == "i"
    assert results["rank"].dtype.kind == "i"
    assert results["weight_kg"].dtype.kind in "if"


@needs_real
def test_real_pair_summary_and_first_response():
    ratings = load_ratings()
    summary = pair_summary(ratings)
    assert len(summary) == 28
    assert (summary["n"] == 45).all()
    assert summary["mean"].between(1, 5).all()
    assert list(summary["pair_id"]) == sorted(summary["pair_id"])
    first = first_response_only(ratings)
    assert first["response_id"].nunique() == 42
    assert first["respondent_id"].nunique() == 42
    assert len(first) == 42 * 28 == 1176


# --- pair_id ---------------------------------------------------------------------------------


def test_pair_id_symmetric_and_sorted():
    assert pair_id("A8", "A4") == pair_id("A4", "A8") == "A4-A8"
    assert pair_id("A1", "A2") == "A1-A2"


def test_pair_id_same_athlete():
    with pytest.raises(ValueError):
        pair_id("A3", "A3")


# --- synthetic tables ------------------------------------------------------------------------


def ratings_rows(response_ids=(1, 2), respondents=("R01", "R02")):
    rows = []
    for rid, who in zip(response_ids, respondents, strict=True):
        for a, b in PAIRS:
            rows.append({"response_id": rid, "respondent_id": who, "athlete_a": a,
                         "athlete_b": b, "rating": 3})  # fmt: skip
    return rows


def attributes_rows():
    return [
        {"athlete_id": a, "rater_id": "E01", **dict.fromkeys(ATTRIBUTE_COLUMNS, 3)}
        for a in ATHLETES
    ]


def results_rows():
    return [
        {"athlete_id": "A1", "year": 2023, "rank": 1, "weight_kg": 80, "age_category": "u21"},
        {"athlete_id": "A2", "year": 2024, "rank": 2, "weight_kg": 75.5, "age_category": "senior"},
    ]


def write(directory: Path, name: str, rows) -> Path:
    pd.DataFrame(rows).to_csv(directory / name, index=False)
    return directory


def test_synthetic_valid_tables(tmp_path):
    write(tmp_path, "ratings.csv", ratings_rows())
    write(tmp_path, "attributes.csv", attributes_rows())
    write(tmp_path, "results.csv", results_rows())
    ratings = load_ratings(tmp_path)
    assert len(ratings) == 56
    assert len(pair_summary(ratings)) == 28
    assert len(load_attributes(tmp_path)) == 8
    assert len(load_results(tmp_path)) == 2


def test_ratings_reordered_to_canonical(tmp_path):
    rows = ratings_rows()
    rows[0].update(athlete_a="A2", athlete_b="A1")
    write(tmp_path, "ratings.csv", rows)
    ratings = load_ratings(tmp_path)
    assert ratings.loc[0, ["athlete_a", "athlete_b", "pair_id"]].tolist() == ["A1", "A2", "A1-A2"]


def test_first_response_only_synthetic(tmp_path):
    rows = ratings_rows((1, 2, 3), ("R01", "R02", "R01"))
    write(tmp_path, "ratings.csv", rows)
    first = first_response_only(load_ratings(tmp_path))
    assert sorted(first["response_id"].unique()) == [1, 2]


def test_pair_summary_std_ddof1(tmp_path):
    rows = ratings_rows()
    for row in rows:
        if row["response_id"] == 2:
            row["rating"] = 5
    write(tmp_path, "ratings.csv", rows)
    summary = pair_summary(load_ratings(tmp_path))
    assert summary["mean"].eq(4.0).all()
    assert summary["std"].round(6).eq(round(2**0.5, 6)).all()
    assert summary["median"].eq(4.0).all()


def _ratings_case(mutate):
    rows = ratings_rows()
    mutate(rows)
    return "ratings.csv", rows


def _attr_case(mutate):
    rows = attributes_rows()
    mutate(rows)
    return "attributes.csv", rows


def _res_case(mutate):
    rows = results_rows()
    mutate(rows)
    return "results.csv", rows


CASES = {
    "ratings missing column": _ratings_case(lambda r: [x.pop("rating") for x in r]),
    "ratings extra column": _ratings_case(lambda r: r[0].update(extra="x")),
    "ratings empty value": _ratings_case(lambda r: r[0].update(respondent_id="")),
    "ratings out of range": _ratings_case(lambda r: r[0].update(rating=6)),
    "ratings zero": _ratings_case(lambda r: r[0].update(rating=0)),
    "ratings non-integer": _ratings_case(lambda r: r[0].update(rating="3.5")),
    "ratings unknown athlete": _ratings_case(lambda r: r[0].update(athlete_a="A9")),
    "ratings bad athlete format": _ratings_case(lambda r: r[0].update(athlete_a="X1")),
    "ratings bad respondent format": _ratings_case(lambda r: r[0].update(respondent_id="R1")),
    "ratings self pair": _ratings_case(lambda r: r[0].update(athlete_b=r[0]["athlete_a"])),
    "ratings missing pair": _ratings_case(lambda r: r.pop()),
    "ratings repeated pair": _ratings_case(
        lambda r: r[1].update(athlete_a=r[0]["athlete_a"], athlete_b=r[0]["athlete_b"])
    ),
    "ratings reversed duplicate pair": _ratings_case(
        lambda r: r[1].update(athlete_a=r[0]["athlete_b"], athlete_b=r[0]["athlete_a"])
    ),
    "ratings response with two respondents": _ratings_case(
        lambda r: r[0].update(respondent_id="R09")
    ),
    "attributes missing column": _attr_case(lambda r: [x.pop("power") for x in r]),
    "attributes empty value": _attr_case(lambda r: r[0].update(power="")),
    "attributes out of range": _attr_case(lambda r: r[0].update(technique=0)),
    "attributes unknown athlete": _attr_case(lambda r: r[0].update(athlete_id="A9")),
    "attributes bad rater": _attr_case(lambda r: r[0].update(rater_id="E1")),
    "attributes duplicate key": _attr_case(lambda r: r.append(dict(r[0]))),
    "results missing column": _res_case(lambda r: [x.pop("rank") for x in r]),
    "results empty value": _res_case(lambda r: r[0].update(weight_kg="")),
    "results unknown athlete": _res_case(lambda r: r[0].update(athlete_id="A0")),
    "results bad category": _res_case(lambda r: r[0].update(age_category="master")),
    "results non-numeric weight": _res_case(lambda r: r[0].update(weight_kg="heavy")),
    "results non-integer year": _res_case(lambda r: r[0].update(year="20x3")),
    "results rank zero": _res_case(lambda r: r[0].update(rank=0)),
    "results duplicate athlete-year": _res_case(lambda r: r.append(dict(r[0]))),
}

LOADERS = {
    "ratings.csv": load_ratings,
    "attributes.csv": load_attributes,
    "results.csv": load_results,
}


@pytest.mark.parametrize("case", list(CASES))
def test_schema_violations(tmp_path, case):
    name, rows = CASES[case]
    write(tmp_path, name, rows)
    with pytest.raises(SchemaError):
        LOADERS[name](tmp_path)


def test_missing_file(tmp_path):
    with pytest.raises(SchemaError):
        load_ratings(tmp_path)
