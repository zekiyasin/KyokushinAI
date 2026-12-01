"""kyokushinai.models: adapter contract, leakage, ridge sanity on SYNTHETIC data, CLI smoke.

Synthetic feature tables here are labelled SYNTHETIC and use pseudonymous ids only.
"""

from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from kyokushinai import data, models
from kyokushinai import eval as ev
from kyokushinai.data import load_ratings
from kyokushinai.features import FEATURE_GROUPS
from kyokushinai.models import (
    MODEL_KINDS,
    FeatureModel,
    build_features,
    check_feature_table,
    chosen_alpha,
    feature_columns,
    make_estimator,
    run_all,
)

needs_real = pytest.mark.skipif(not data.ANON_DIR.exists(), reason="data/anon not generated yet")
PAIRS = [f"{a}-{b}" for a, b in combinations(data.ATHLETES, 2)]


def synthetic_features(seed=0, n_cols=3):
    """SYNTHETIC pair feature table (28 pairs x n_cols), not derived from any real data."""
    rng = np.random.default_rng(seed)
    cols = [f"syn{i}" for i in range(n_cols)]
    return pd.DataFrame(rng.normal(size=(28, n_cols)), index=pd.Index(PAIRS, name="pair_id"),
                        columns=cols)


def adapter(kind, features, seed=0):
    return FeatureModel(kind, features, list(features.columns), seed=seed)


@pytest.fixture(scope="module")
def real_features():
    return build_features()


@pytest.fixture(scope="module")
def ratings():
    return load_ratings()


# --- configuration ---------------------------------------------------------------------------


def test_feature_sets_are_pre_registered():
    assert len(feature_columns("all")) == 22
    assert feature_columns("overall") == ("overall_absdiff", "overall_sum")
    with pytest.raises(ValueError):
        feature_columns("attributes")


def test_estimators_need_seed_when_random():
    assert make_estimator("ridge", None) is not None
    for kind in ("random_forest", "gradient_boosting"):
        with pytest.raises(ValueError):
            make_estimator(kind, None)
    with pytest.raises(ValueError):
        make_estimator("svm", 0)


@needs_real
def test_feature_table_has_no_rating_or_target_columns(real_features, ratings):
    # features come from attributes.csv and results.csv only; build_features never reads ratings
    expected = {c for group in FEATURE_GROUPS.values() for c in group}
    assert set(real_features.columns) == expected and real_features.shape == (28, 22)
    assert set(real_features.index) == set(ratings["pair_id"])
    for column in real_features.columns:
        assert not any(f in column.lower() for f in ("rating", "target", "enjoy"))
    check_feature_table(real_features)
    with pytest.raises(ValueError):
        check_feature_table(real_features.assign(mean_rating=1.0))


# --- adapter contract ------------------------------------------------------------------------


@pytest.mark.parametrize("kind", MODEL_KINDS)
def test_adapter_contract_and_determinism(kind):
    feats = synthetic_features()
    train = pd.Series(np.linspace(2, 4, 20), index=pd.Index(PAIRS[:20], name="pair_id"))
    test = tuple(PAIRS[20:])
    pred = adapter(kind, feats)(train, test)
    assert pred.shape == (8,) and np.all(np.isfinite(pred))
    back = adapter(kind, feats)(train, tuple(reversed(test)))
    np.testing.assert_allclose(back[::-1], pred)
    np.testing.assert_array_equal(adapter(kind, feats)(train, test), pred)


def test_unknown_pair_raises():
    feats = synthetic_features().drop(index=PAIRS[-1])
    train = pd.Series(1.0, index=PAIRS[:5])
    with pytest.raises(ValueError):
        adapter("ridge", feats)(train, (PAIRS[-1],))


def test_ridge_recovers_linear_synthetic_target():
    feats = synthetic_features(seed=1)
    y = 3.0 + 0.5 * feats["syn0"] - 0.2 * feats["syn1"]
    train_pairs, test_pairs = PAIRS[:21], tuple(PAIRS[21:])
    model = adapter("ridge", feats)
    pred = model(y.loc[train_pairs], test_pairs)
    np.testing.assert_allclose(pred, y.loc[list(test_pairs)].to_numpy(), atol=0.02)
    assert chosen_alpha(model.last_estimator_) <= 0.1


@pytest.mark.parametrize("kind", MODEL_KINDS)
def test_constant_column_in_training_fold(kind):
    feats = synthetic_features(n_cols=2)
    feats["const_in_train"] = 1.0
    feats.loc[PAIRS[-1], "const_in_train"] = 2.0  # differs only on a test pair
    train = pd.Series(np.arange(21, dtype=float), index=PAIRS[:21])
    pred = adapter(kind, feats)(train, tuple(PAIRS[21:]))
    assert np.all(np.isfinite(pred))


def test_scaler_and_alpha_ignore_test_rows():
    feats = synthetic_features(seed=2)
    y = pd.Series(feats["syn0"] * 0.3 + np.linspace(0, 1, 28), index=feats.index)
    train_pairs, test_pairs = PAIRS[:21], tuple(PAIRS[21:])
    extreme = feats.copy()
    extreme.loc[list(test_pairs)] = 1e6
    clean, dirty = adapter("ridge", feats), adapter("ridge", extreme)
    clean(y.loc[train_pairs], test_pairs)
    dirty(y.loc[train_pairs], test_pairs)
    a, b = clean.last_estimator_, dirty.last_estimator_
    np.testing.assert_array_equal(a[0].mean_, b[0].mean_)
    np.testing.assert_array_equal(a[0].scale_, b[0].scale_)
    assert chosen_alpha(a) == chosen_alpha(b)
    np.testing.assert_array_equal(a[-1].coef_, b[-1].coef_)


# --- leakage on the real data ----------------------------------------------------------------


@needs_real
@pytest.mark.parametrize("protocol", ev.PROTOCOLS)
def test_corrupting_test_ratings_does_not_change_model_predictions(ratings, real_features,
                                                                    protocol):
    rng = np.random.default_rng(1)
    folds = ev.make_folds(ratings, protocol, n_folds=5, seed=0)[:3]
    for fold in folds:
        corrupted = ratings.copy()
        mask = corrupted["pair_id"].isin(fold.test_pairs)
        if fold.test_respondents is not None:
            mask &= corrupted["respondent_id"].isin(fold.test_respondents)
        corrupted.loc[mask, "rating"] = rng.integers(1, 6, size=int(mask.sum()))
        for kind in MODEL_KINDS:
            for feature_set in models.FEATURE_SETS:
                make = models.model_factory(kind, real_features, feature_set)
                clean = ev.evaluate_fold(make(0), ratings, fold)
                dirty = ev.evaluate_fold(make(0), corrupted, fold)
                np.testing.assert_array_equal(clean.y_pred, dirty.y_pred)
                assert not np.allclose(clean.y_true, dirty.y_true)


# --- comparison table and CLI ----------------------------------------------------------------


@needs_real
def test_run_all_small(ratings, real_features):
    table = run_all(
        ratings,
        real_features,
        kinds=("ridge", "gradient_boosting"),
        feature_sets=("overall",),
        split_seeds=(0,),
        model_seeds=(0, 1),
        protocols=("athlete_out", "respondent_grouped"),
    )
    # athlete_out: 2 baselines + 2 models; respondent_grouped: 3 baselines (pair_mean) + 2 models
    assert len(table) == 4 + 5
    base = table[table["predictor"] == "athlete_mean"]
    assert (base["d_athlete_mean"] == 0).all()
    ao = table[table["protocol"] == "athlete_out"]
    assert "pair_mean" not in set(ao["predictor"])
    assert ao["d_pair_mean"].isna().all() and (ao["d_pair_mean_wins"] == "n/a").all()
    rg = table[table["protocol"] == "respondent_grouped"]
    assert rg["d_pair_mean"].notna().all()
    assert (rg.loc[rg["predictor"] == "pair_mean", "d_pair_mean_wins"] == "0/5").all()
    for _, row in table.iterrows():
        wins, n = row["d_grand_mean_wins"].split("/")
        assert int(n) == row["d_grand_mean_n"] and 0 <= int(wins) <= int(n)
    gb = table[(table["predictor"] == "gradient_boosting") & (table["protocol"] == "athlete_out")]
    assert gb["n_runs"].item() == 2 and gb["d_grand_mean_n"].item() == 8
    ridge = table[(table["predictor"] == "ridge") & (table["protocol"] == "respondent_grouped")]
    assert ridge["n_runs"].item() == 1 and ridge["d_athlete_mean_n"].item() == 5
    again = run_all(
        ratings,
        real_features,
        kinds=("gradient_boosting",),
        feature_sets=("overall",),
        split_seeds=(0,),
        model_seeds=(0, 1),
        protocols=("athlete_out",),
    )
    pd.testing.assert_frame_equal(
        again.reset_index(drop=True),
        table[(table["protocol"] == "athlete_out") & (table["predictor"] != "ridge")].reset_index(
            drop=True
        ),
    )


@needs_real
def test_cli_smoke(monkeypatch, capsys):
    real_run_all = models.run_all

    def small(ratings, features, **_):
        return real_run_all(
            ratings, features, kinds=("ridge",), feature_sets=("overall",), split_seeds=(0,)
        )

    monkeypatch.setattr(models, "run_all", small)
    assert models.main(["--first-response-only"]) == 0
    out = capsys.readouterr().out
    assert "1176 ratings" in out and "== athlete_out" in out and "d_athlete_mean" in out
    assert "not independent" in out and "paired difference to pair_mean" in out
    assert "0/5" in out and " 5.000000" not in out  # counts print as integers


@needs_real
def test_mae_fold_spread_is_over_seed_averaged_folds(ratings, real_features):
    table = run_all(
        ratings,
        real_features,
        kinds=("gradient_boosting",),
        feature_sets=("overall",),
        split_seeds=(0, 1),
        model_seeds=(0, 1, 2),
        protocols=("respondent_grouped",),
    )
    gb = table[table["predictor"] == "gradient_boosting"].iloc[0]
    assert gb["n_runs"] == 6 and gb["mae_fold_n"] == 10 and gb["spearman_fold_n"] == 30
    assert gb["d_pair_mean_seed_min"] <= gb["d_pair_mean"] <= gb["d_pair_mean_seed_max"]
