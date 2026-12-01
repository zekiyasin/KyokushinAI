"""Shape of the published tables in data/anon/ (these are the project's real data)."""

import csv
from collections import Counter
from pathlib import Path

import pytest

ANON = Path(__file__).resolve().parents[1] / "data" / "anon"

pytestmark = pytest.mark.skipif(not ANON.exists(), reason="data/anon not generated yet")


def rows(name):
    with (ANON / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_ratings():
    ratings = rows("ratings.csv")
    assert len(ratings) == 45 * 28 == 1260
    assert len({r["response_id"] for r in ratings}) == 45
    athletes = {r["athlete_a"] for r in ratings} | {r["athlete_b"] for r in ratings}
    assert athletes == {f"A{i}" for i in range(1, 9)}
    per_pair = Counter((r["athlete_a"], r["athlete_b"]) for r in ratings)
    assert len(per_pair) == 28 and set(per_pair.values()) == {45}
    assert {r["rating"] for r in ratings} <= set("12345")


def test_attributes():
    attributes = rows("attributes.csv")
    assert len(attributes) == 8 * 10
    assert set(Counter(r["athlete_id"] for r in attributes).values()) == {10}
    scores = {v for r in attributes for k, v in r.items() if k not in ("athlete_id", "rater_id")}
    assert scores <= set("12345")


def test_results():
    results = rows("results.csv")
    assert {r["athlete_id"] for r in results} <= {f"A{i}" for i in range(1, 9)}
    assert {r["age_category"] for r in results} <= {"junior", "u21", "senior"}
    assert {r["year"] for r in results} <= {"2022", "2023", "2024"}
