"""kyokushinai.features: symmetry, shapes and hand-computed values (synthetic tables)."""

import inspect
from itertools import combinations

import pandas as pd
import pytest

from kyokushinai import features
from kyokushinai.data import (
    ANON_DIR,
    ATHLETES,
    ATTRIBUTE_COLUMNS,
    load_attributes,
    load_results,
    pair_id,
)
from kyokushinai.features import ATHLETE_COLUMNS, FEATURE_GROUPS, athlete_table, pair_features

REAL = pytest.mark.skipif(not ANON_DIR.exists(), reason="data/anon not generated yet")


def _synthetic_inputs():
    """Synthetic (not real) data: A1-A3, two raters each."""
    rows = []
    base = {"A1": (1, 2), "A2": (3, 5), "A3": (4, 4)}
    for athlete, (low, high) in base.items():
        for rater, value in (("E01", low), ("E02", high)):
            scores = dict.fromkeys(ATTRIBUTE_COLUMNS, value)
            rows.append({"athlete_id": athlete, "rater_id": rater, **scores})
    attributes = pd.DataFrame(rows)
    results = pd.DataFrame(
        {
            "athlete_id": ["A1", "A1", "A2", "A3", "A3", "A3"],
            "year": [2024, 2022, 2023, 2022, 2024, 2023],
            "rank": [3, 1, 2, 5, 2, 4],
            "weight_kg": [80.0, 70.0, 65.0, 90.0, 95.0, 92.0],
            "age_category": ["senior"] * 6,
        }
    )
    return attributes, results


def test_athlete_table_hand_computed():
    table = athlete_table(*_synthetic_inputs())
    assert list(table.index) == ["A1", "A2", "A3"]
    assert list(table.columns) == list(ATHLETE_COLUMNS)
    assert table.loc["A1", "power"] == 1.5
    assert table.loc["A2", "condition"] == 4.0
    assert table.loc["A3", "overall"] == 4.0
    assert table.loc["A1", "overall"] == 1.5
    assert table.loc["A1", "weight_kg"] == 80.0  # latest year 2024, not last row order
    assert table.loc["A3", "weight_kg"] == 95.0
    assert table.loc["A1", "best_rank"] == 1
    assert table.loc["A3", "best_rank"] == 2
    assert table.loc["A1", "mean_rank"] == 2.0
    assert table.loc["A3", "mean_rank"] == pytest.approx(11 / 3)
    assert table.loc["A2", "n_results"] == 1
    assert table.loc["A3", "n_results"] == 3


def test_pair_features_hand_computed():
    table = athlete_table(*_synthetic_inputs())
    feats = pair_features(table)
    assert list(feats.index) == ["A1-A2", "A1-A3", "A2-A3"]
    row = feats.loc["A1-A3"]
    assert row["power_absdiff"] == 2.5
    assert row["power_sum"] == 5.5
    assert row["weight_kg_absdiff"] == 15.0
    assert row["weight_kg_sum"] == 175.0
    assert row["best_rank_absdiff"] == 1
    assert row["best_rank_sum"] == 3
    assert row["mean_rank_absdiff"] == pytest.approx(11 / 3 - 2.0)
    assert row["n_results_sum"] == 5
    assert not feats.isna().any().any()


def test_missing_results_raises():
    attributes, results = _synthetic_inputs()
    with pytest.raises(ValueError, match="A3"):
        athlete_table(attributes, results[results["athlete_id"] != "A3"])


def test_athlete_set_mismatch_raises():
    attributes, results = _synthetic_inputs()
    with pytest.raises(ValueError, match="only in results.*A4"):
        athlete_table(attributes, pd.concat([results, results.iloc[[0]].assign(athlete_id="A4")]))
    with pytest.raises(ValueError, match="only in attributes.*A3"):
        athlete_table(attributes, results[results["athlete_id"] != "A3"])


def test_unbalanced_raters_raises():
    attributes, results = _synthetic_inputs()
    with pytest.raises(ValueError, match="unbalanced"):
        athlete_table(attributes.iloc[:-1], results)


def test_duplicate_pair_raises():
    table = athlete_table(*_synthetic_inputs())
    for pairs in ([("A1", "A2"), ("A1", "A2")], [("A1", "A2"), ("A2", "A1")]):
        with pytest.raises(ValueError, match="duplicate pair"):
            pair_features(table, pairs)


def test_unknown_athlete_and_self_pair_raise():
    table = athlete_table(*_synthetic_inputs())
    with pytest.raises(ValueError, match="unknown"):
        pair_features(table, [("A1", "A9")])
    with pytest.raises(ValueError):
        pair_features(table, [("A1", "A1")])


def test_symmetry_all_pairs_synthetic():
    table = athlete_table(*_synthetic_inputs())
    for a, b in combinations(table.index, 2):
        pd.testing.assert_frame_equal(
            pair_features(table, [(a, b)]), pair_features(table, [(b, a)])
        )


def test_feature_groups_cover_columns_once():
    table = athlete_table(*_synthetic_inputs())
    feats = pair_features(table)
    flat = [c for cols in FEATURE_GROUPS.values() for c in cols]
    assert len(flat) == len(set(flat))
    assert set(flat) == set(feats.columns)
    assert len(feats.columns) == 2 * len(table.columns)


def test_module_does_not_use_survey_ratings():
    for func in (features.athlete_table, features.pair_features):
        assert not any("rating" in p for p in inspect.signature(func).parameters)
    assert "load_ratings" not in inspect.getsource(features)


@REAL
def test_real_data():
    table = athlete_table(load_attributes(), load_results())
    assert len(table) == 8
    assert list(table.index) == list(ATHLETES)
    feats = pair_features(table)
    assert len(feats) == 28
    assert len(feats.columns) == 2 * len(table.columns)
    assert not feats.isna().any().any()
    assert list(feats.index) == sorted(feats.index)
    for a, b in combinations(ATHLETES, 2):
        left = pair_features(table, [(a, b)])
        right = pair_features(table, [(b, a)])
        pd.testing.assert_frame_equal(left, right)
        assert list(left.index) == [pair_id(a, b)]
