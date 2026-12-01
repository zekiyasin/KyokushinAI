"""kyokushinai.permcheck: equivalence of the collapsed table, permutation helpers, determinism,
and a SYNTHETIC unrelated-vs-related feature contrast. Pseudonymous ids only."""

from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from kyokushinai import data
from kyokushinai import eval as ev
from kyokushinai.data import ATHLETES, load_attributes, load_ratings, load_results
from kyokushinai.features import athlete_table, pair_features
from kyokushinai.models import FeatureModel, feature_columns
from kyokushinai.permcheck import (
    collapse_to_pair_means,
    feature_permutation,
    main,
    permute_athletes,
    permute_pair_labels,
    target_permutation,
)

needs_real = pytest.mark.skipif(not data.ANON_DIR.exists(), reason="data/anon not generated yet")


@pytest.fixture(scope="module")
def ratings():
    return load_ratings()


@pytest.fixture(scope="module")
def athletes():
    return athlete_table(load_attributes(), load_results())


@needs_real
@pytest.mark.parametrize("protocol", ["athlete_out", "pair_out"])
def test_collapsed_table_gives_identical_results(ratings, athletes, protocol):
    collapsed = collapse_to_pair_means(ratings)
    assert len(collapsed) == 28
    feats = pair_features(athletes)
    for make in (
        ev.AthleteMean,
        lambda: FeatureModel("ridge", feats, feature_columns("all")),
    ):
        full = ev.evaluate(make(), ratings, protocol)
        small = ev.evaluate(make(), collapsed, protocol)
        np.testing.assert_allclose(full.folds["mae"], small.folds["mae"], rtol=1e-12)
        np.testing.assert_allclose(full.predictions["y_pred"], small.predictions["y_pred"])


@needs_real
def test_permute_pair_labels(ratings):
    collapsed = collapse_to_pair_means(ratings)
    shuffled = permute_pair_labels(collapsed, np.random.default_rng(0))
    assert sorted(shuffled["pair_id"]) == sorted(collapsed["pair_id"])
    assert sorted(shuffled["rating"]) == sorted(collapsed["rating"])
    assert (shuffled["athlete_a"] + "-" + shuffled["athlete_b"] == shuffled["pair_id"]).all()
    assert not (shuffled["pair_id"] == collapsed["pair_id"]).all()


@needs_real
def test_permute_athletes(athletes):
    shuffled = permute_athletes(athletes, np.random.default_rng(0))
    assert list(shuffled.index) == list(athletes.index)
    key = lambda t: sorted(map(tuple, t.to_numpy().round(12)))  # noqa: E731
    assert key(shuffled) == key(athletes)


@needs_real
def test_deterministic(ratings, athletes):
    def once():
        rng = np.random.default_rng(3)
        t = target_permutation(ratings, pair_features(athletes), 2, rng)
        f = feature_permutation(ratings, athletes, 3, rng)
        return t, f

    (t1, f1), (t2, f2) = once(), once()
    pd.testing.assert_frame_equal(t1, t2)
    pd.testing.assert_frame_equal(f1, f2)
    assert set(t1["predictor"]) == {"grand_mean", "athlete_mean", "ridge"}
    # observed ridge/all athlete_out equals the recorded value (docs/deney-gunlugu.md D-3);
    # if data/anon is regenerated and this changes, update the log entry, not just this number
    row = t1[(t1["predictor"] == "ridge") & (t1["feature_set"] == "all")
             & (t1["protocol"] == "athlete_out")]
    assert row["observed"].item() == pytest.approx(0.200531, abs=5e-7)


def _synthetic(related: bool):
    """SYNTHETIC athlete table (8 x 22 noise columns named like the real ones) and ratings."""
    rng = np.random.default_rng(42)
    real_columns = ("condition", "power", "endurance", "technique", "combination",
                    "flexibility", "overall", "weight_kg", "best_rank", "mean_rank", "n_results")
    table = pd.DataFrame(rng.normal(size=(8, 11)), index=pd.Index(ATHLETES, name="athlete_id"),
                         columns=list(real_columns))
    effect = table["overall"] if related else pd.Series(rng.normal(size=8), index=ATHLETES)
    rows = []
    for a, b in combinations(ATHLETES, 2):
        value = 3 + 0.5 * (effect[a] + effect[b]) + rng.normal(scale=0.05)
        rows.append({"response_id": 1, "respondent_id": "R01", "athlete_a": a, "athlete_b": b,
                     "pair_id": f"{a}-{b}", "rating": value})
    return pd.DataFrame(rows), table


def test_synthetic_unrelated_features_give_no_advantage():
    ratings, table = _synthetic(related=False)
    res = feature_permutation(ratings, table, 20, np.random.default_rng(0))
    overall = res[res["feature_set"] == "overall"]
    for _, row in overall.iterrows():
        le = int(row["perm_le_observed"].split("/")[0])
        assert le >= 4  # observed is not extreme among the shuffles
    related_ratings, related_table = _synthetic(related=True)
    res = feature_permutation(related_ratings, related_table, 20, np.random.default_rng(0))
    for _, row in res[res["feature_set"] == "overall"].iterrows():
        assert row["perm_le_observed"] == "0/20"


@needs_real
def test_cli_smoke(capsys):
    assert main(["--target-perms", "2", "--feature-perms", "2"]) == 0
    out = capsys.readouterr().out
    assert "not a significance test" in out and "ridge only" in out
    assert "== target permutation" in out and "== feature permutation" in out
