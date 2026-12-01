"""kyokushinai.eval: fold structure, leakage, baselines and metrics against hand-computed values.

Small tables here are SYNTHETIC (pseudonymous ids only); real-data tests read data/anon.
"""

from collections import Counter
from itertools import combinations
from math import isnan, sqrt

import numpy as np
import pandas as pd
import pytest

from kyokushinai import data
from kyokushinai.data import first_response_only, load_ratings
from kyokushinai.eval import (
    PROTOCOLS,
    AthleteMean,
    GrandMean,
    athlete_out_folds,
    evaluate,
    evaluate_fold,
    held_out_targets,
    mae,
    make_folds,
    pair_out_folds,
    respondent_folds,
    spearman,
    training_targets,
)

needs_real = pytest.mark.skipif(not data.ANON_DIR.exists(), reason="data/anon not generated yet")


@pytest.fixture(scope="module")
def ratings() -> pd.DataFrame:
    return load_ratings()


def synthetic_ratings(athletes, responses, value):
    """SYNTHETIC ratings: ``responses`` is [(response_id, respondent_id)], ``value(resp, a, b)``."""
    rows = []
    for response_id, respondent in responses:
        for a, b in combinations(athletes, 2):
            rows.append(
                {
                    "response_id": response_id,
                    "respondent_id": respondent,
                    "athlete_a": a,
                    "athlete_b": b,
                    "pair_id": f"{a}-{b}",
                    "rating": value(response_id, a, b),
                }
            )
    return pd.DataFrame(rows)


# --- metrics ---------------------------------------------------------------------------------


def test_mae_hand():
    assert mae([1, 2, 3], [2, 2, 1]) == pytest.approx((1 + 0 + 2) / 3)
    with pytest.raises(ValueError):
        mae([], [])
    with pytest.raises(ValueError):
        mae([1, 2], [1])


def test_spearman_hand():
    # d = 0, 1, -1, 0 -> 1 - 6 * 2 / (4 * 15) = 0.8
    assert spearman([1, 2, 3, 4], [1, 3, 2, 4]) == pytest.approx(0.8)
    # ties: ranks (1, 2.5, 2.5, 4) vs (1, 2, 3, 4) -> 4.5 / sqrt(4.5 * 5) = 3 / sqrt(10)
    assert spearman([1, 2, 2, 3], [1, 2, 3, 4]) == pytest.approx(3 / sqrt(10))
    assert spearman([1, 2, 3], [30, 20, 10]) == pytest.approx(-1.0)


def test_spearman_undefined_is_nan_not_zero():
    assert isnan(spearman([1, 2, 3], [2.5, 2.5, 2.5]))
    assert isnan(spearman([3, 3, 3], [1, 2, 3]))
    assert isnan(spearman([1.0], [2.0]))


# --- baselines on hand-computed SYNTHETIC targets --------------------------------------------


def test_grand_mean_hand():
    train = pd.Series({"A1-A2": 4.0, "A1-A3": 3.0, "A2-A3": 2.0})
    np.testing.assert_allclose(GrandMean()(train, ("A1-A4", "A2-A4")), [3.0, 3.0])


def test_athlete_mean_hand_with_unseen_athlete():
    # y12 = 4, y13 = 3, y23 = 2, sum(e) = 0 -> mu = 3, e1 = 1, e2 = 0, e3 = -1; A4 unseen -> e4 = 0.
    train = pd.Series({"A1-A2": 4.0, "A1-A3": 3.0, "A2-A3": 2.0})
    mu, effects = AthleteMean.fit(train)
    assert mu == pytest.approx(3.0)
    assert effects == pytest.approx({"A1": 1.0, "A2": 0.0, "A3": -1.0})
    pred = AthleteMean()(train, ("A1-A4", "A2-A4", "A3-A4", "A1-A2"))
    np.testing.assert_allclose(pred, [4.0, 3.0, 2.0, 4.0])


def test_athlete_mean_recovers_exact_additive_targets():
    effects = {"A1": 0.5, "A2": -0.5, "A3": 0.2, "A4": -0.2}
    pairs = [f"{a}-{b}" for a, b in combinations(effects, 2)]
    y = pd.Series({p: 3.0 + effects[p[:2]] + effects[p[3:]] for p in pairs})
    held = "A2-A3"
    pred = AthleteMean()(y.drop(held), (held,))
    assert pred[0] == pytest.approx(y[held])


# --- fold structure on the real data ---------------------------------------------------------


@needs_real
def test_athlete_out_folds(ratings):
    folds = athlete_out_folds(ratings)
    assert [f.held_out for f in folds] == list(data.ATHLETES)
    coverage = Counter()
    for fold in folds:
        assert len(fold.test_pairs) == 7 and len(fold.train_pairs) == 21
        assert all(fold.held_out not in p.split("-") for p in fold.train_pairs)
        assert all(fold.held_out in p.split("-") for p in fold.test_pairs)
        assert not set(fold.train_pairs) & set(fold.test_pairs)
        train_rows = ratings[ratings["pair_id"].isin(fold.train_pairs)]
        assert fold.held_out not in set(train_rows["athlete_a"]) | set(train_rows["athlete_b"])
        coverage.update(fold.test_pairs)
    assert len(coverage) == 28 and set(coverage.values()) == {2}


@needs_real
def test_pair_out_folds(ratings):
    folds = pair_out_folds(ratings)
    assert len(folds) == 28
    tested = [p for f in folds for p in f.test_pairs]
    assert sorted(tested) == sorted(ratings["pair_id"].unique())
    for fold in folds:
        assert len(fold.test_pairs) == 1 and len(fold.train_pairs) == 27
        assert fold.test_pairs[0] not in fold.train_pairs


@needs_real
@pytest.mark.parametrize("n_folds", [2, 5, 10])
def test_respondent_folds(ratings, n_folds):
    folds = respondent_folds(ratings, n_folds, seed=7)
    respondents = set(ratings["respondent_id"])
    assert len(folds) == n_folds
    seen = Counter()
    for fold in folds:
        assert not set(fold.train_respondents) & set(fold.test_respondents)
        assert set(fold.train_respondents) | set(fold.test_respondents) == respondents
        assert len(fold.train_pairs) == len(fold.test_pairs) == 28
        seen.update(fold.test_respondents)
        # every response of a held-out respondent is on the test side, none on the train side
        test_rows = ratings[ratings["respondent_id"].isin(fold.test_respondents)]
        train_rows = ratings[ratings["respondent_id"].isin(fold.train_respondents)]
        assert not set(test_rows["response_id"]) & set(train_rows["response_id"])
        assert len(test_rows) + len(train_rows) == len(ratings)
    assert set(seen) == respondents and set(seen.values()) == {1}
    counts = ratings.groupby("respondent_id")["response_id"].nunique()
    assert counts["R02"] == 2 and counts["R29"] == 3


@needs_real
def test_respondent_folds_seeded(ratings):
    first = respondent_folds(ratings, 5, seed=3)
    assert first == respondent_folds(ratings, 5, seed=3)
    assert first != respondent_folds(ratings, 5, seed=4)
    with pytest.raises(ValueError):
        make_folds(ratings, "respondent_grouped", n_folds=5, seed=None)
    with pytest.raises(ValueError):
        respondent_folds(ratings, 1, seed=0)


# --- leakage ---------------------------------------------------------------------------------


class Spy:
    """Records what the predictor is given; predicts with the athlete-mean baseline."""

    name = "spy"

    def __init__(self):
        self.calls = []

    def __call__(self, train, test_pairs):
        self.calls.append((train.copy(), test_pairs))
        return AthleteMean()(train, test_pairs)


def _corrupt_test_side(ratings, fold, rng):
    """Replace every test-side rating of ``fold`` with a random 1-5 value."""
    out = ratings.copy()
    mask = out["pair_id"].isin(fold.test_pairs)
    if fold.test_respondents is not None:
        mask &= out["respondent_id"].isin(fold.test_respondents)
    out.loc[mask, "rating"] = rng.integers(1, 6, size=int(mask.sum()))
    return out


@needs_real
@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_corrupting_test_ratings_does_not_change_predictions(ratings, protocol):
    rng = np.random.default_rng(0)
    for fold in make_folds(ratings, protocol, n_folds=5, seed=11):
        corrupted = _corrupt_test_side(ratings, fold, rng)
        pd.testing.assert_series_equal(
            training_targets(ratings, fold), training_targets(corrupted, fold)
        )
        assert not np.allclose(
            held_out_targets(ratings, fold), held_out_targets(corrupted, fold)
        )
        for make in (GrandMean, AthleteMean, Spy):
            clean = evaluate_fold(make(), ratings, fold)
            dirty = evaluate_fold(make(), corrupted, fold)
            np.testing.assert_array_equal(clean.y_pred, dirty.y_pred)


@needs_real
@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_predictor_never_receives_test_targets(ratings, protocol):
    spy = Spy()
    evaluate(spy, ratings, protocol, n_folds=5, seed=0)
    folds = make_folds(ratings, protocol, n_folds=5, seed=0)
    assert len(spy.calls) == len(folds)
    for (train, test_pairs), fold in zip(spy.calls, folds, strict=True):
        assert test_pairs == fold.test_pairs
        assert list(train.index) == sorted(fold.train_pairs)
        if protocol != "respondent_grouped":
            assert not set(train.index) & set(test_pairs)
        if protocol == "athlete_out":
            assert all(fold.held_out not in p.split("-") for p in train.index)


# --- evaluate on hand-computed SYNTHETIC data ------------------------------------------------

ATH4 = ("A1", "A2", "A3", "A4")
# SYNTHETIC pair values (one respondent): A1-A2 1, A1-A3 2, A1-A4 3, A2-A3 4, A2-A4 5, A3-A4 6
VALUES = dict(zip([f"{a}-{b}" for a, b in combinations(ATH4, 2)], range(1, 7), strict=True))


def _one_respondent():
    return synthetic_ratings(ATH4, [(1, "R01")], lambda r, a, b: VALUES[f"{a}-{b}"])


def test_pair_out_grand_mean_hand():
    res = evaluate(GrandMean(), _one_respondent(), "pair_out")
    # held-out y, prediction (21 - y) / 5, |error| = |6y - 21| / 5
    errors = [abs(6 * y - 21) / 5 for y in range(1, 7)]
    np.testing.assert_allclose(res.folds["mae"], errors)
    s = res.summary
    assert s.n_folds == s.mae_n == 6
    assert s.mae_mean == pytest.approx(np.mean(errors))
    assert s.mae_std == pytest.approx(np.std(errors, ddof=1))
    assert s.spearman_kind == "pooled_oof"
    # constant predictor: NaN, although the raw pooled LOO correlation would be exactly -1
    assert isnan(s.spearman) and isnan(s.spearman_std) and s.spearman_n == 0
    assert spearman(res.predictions["y_true"], res.predictions["y_pred"]) == pytest.approx(-1.0)
    assert res.folds["spearman"].isna().all()


def test_athlete_out_grand_mean_spearman_nan_and_athlete_mean_hand():
    table = _one_respondent()
    gm = evaluate(GrandMean(), table, "athlete_out").summary
    assert gm.spearman_kind == "per_fold" and isnan(gm.spearman) and gm.spearman_n == 0
    # held out A4: train A1-A2 1, A1-A3 2, A2-A3 4 -> mu = 7/3, e1 = -5/3, e2 = 1/3, e3 = 4/3
    # predictions A1-A4 2/3, A2-A4 8/3, A3-A4 11/3 vs truth 3, 5, 6 -> |error| = 7/3 each
    am = evaluate(AthleteMean(), table, "athlete_out")
    row = am.folds.set_index("held_out").loc["A4"]
    assert row["mae"] == pytest.approx(7 / 3)
    assert row["spearman"] == pytest.approx(1.0)
    assert row["n_train_pairs"] == 3 and row["n_test_pairs"] == 3


def test_respondent_grouped_targets_use_only_own_side():
    # SYNTHETIC: R01 rates every pair 1, R02 (two responses) rates 5 and 3 -> mean 4.
    responses = [(1, "R01"), (2, "R02"), (3, "R02")]
    table = synthetic_ratings(ATH4, responses, lambda r, a, b: {1: 1, 2: 5, 3: 3}[r])
    res = evaluate(GrandMean(), table, "respondent_grouped", n_folds=2, seed=0)
    by_held = res.folds.set_index("held_out")
    # R01 held out: train mean 4, truth 1 -> MAE 3; R02 held out: train 1, truth 4 -> MAE 3
    assert by_held.loc["R01", "mae"] == pytest.approx(3.0)
    assert by_held.loc["R02", "mae"] == pytest.approx(3.0)
    assert by_held.loc["R02", "n_test_ratings"] == 12
    assert res.summary.mae_mean == pytest.approx(3.0) and res.summary.mae_std == 0.0


def test_predictor_output_validation():
    table = _one_respondent()
    with pytest.raises(ValueError):
        evaluate(lambda train, pairs: [1.0], table, "athlete_out")
    with pytest.raises(ValueError):
        evaluate(lambda train, pairs: [np.nan] * len(pairs), table, "pair_out")

    def reversed_series(train, pairs):
        return pd.Series({p: float(VALUES[p]) for p in reversed(pairs)})

    res = evaluate(reversed_series, table, "athlete_out")
    assert (res.folds["mae"] == 0).all()
    with pytest.raises(ValueError):
        evaluate(lambda t, p: None, table, "unknown")


# --- real-data end to end ---------------------------------------------------------------------


@needs_real
@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_evaluate_real_shapes_and_determinism(ratings, protocol):
    a = evaluate(AthleteMean(), ratings, protocol, n_folds=5, seed=0)
    b = evaluate(AthleteMean(), ratings, protocol, n_folds=5, seed=0)
    pd.testing.assert_frame_equal(a.folds, b.folds)
    expected = {"athlete_out": 8, "pair_out": 28, "respondent_grouped": 5}[protocol]
    assert a.summary.n_folds == expected == len(a.folds)
    assert a.summary.mae_n == expected
    sub = evaluate(GrandMean(), first_response_only(ratings), protocol, n_folds=5, seed=0)
    assert sub.summary.n_folds == expected


@needs_real
def test_cli_runs(capsys):
    from kyokushinai.eval import main

    assert main(["--seed", "0", "--folds", "5"]) == 0
    out = capsys.readouterr().out
    assert "1260 ratings" in out and "athlete_mean" in out and "pooled_oof" in out
    assert "single seed=0" in out and "pair_mean" in out and "not independent" in out
    assert main([]) == 0
    out = capsys.readouterr().out
    assert "split seeds=[0, 1, 2, 3, 4]" in out and "mae_run_std" in out
    with pytest.raises(SystemExit):
        main(["--seed", "0", "--seeds", "1", "2"])
    assert main(["--first-response-only"]) == 0
    assert "42 respondents" in capsys.readouterr().out


# --- several seeds ----------------------------------------------------------------------------


def _counting_factory(make):
    seen = []

    def factory(seed):
        seen.append(seed)
        return make()

    return factory, seen


@needs_real
def test_evaluate_seeds_single_seed_matches_evaluate(ratings):
    from kyokushinai.eval import evaluate_seeds

    multi = evaluate_seeds(lambda s: AthleteMean(), ratings, "respondent_grouped", split_seeds=(3,))
    single = evaluate(AthleteMean(), ratings, "respondent_grouped", n_folds=5, seed=3).summary
    s = multi.summary
    assert s.n_runs == 1 and s.n_folds == 5 and s.mae_fold_n == 5
    assert s.mae_mean == pytest.approx(single.mae_mean)
    assert s.mae_fold_std == pytest.approx(single.mae_std)
    assert s.spearman == pytest.approx(single.spearman)
    assert isnan(s.mae_run_std)


@needs_real
def test_evaluate_seeds_crossing_and_run_level_spread(ratings):
    from kyokushinai.eval import evaluate_seeds

    factory, seen = _counting_factory(AthleteMean)
    res = evaluate_seeds(
        factory, ratings, "respondent_grouped", split_seeds=(0, 1), model_seeds=(7, 8)
    )
    assert seen == [7, 8, 7, 8]
    s = res.summary
    # MAE spread is over seed-averaged folds (2 split seeds x 5 folds), not fold rows (20)
    assert s.n_runs == 4 and s.mae_fold_n == 10 and s.spearman_fold_n == 20
    averaged = res.folds.groupby(["split_seed", "fold"])["mae"].mean()
    assert s.mae_fold_std == pytest.approx(np.std(averaged, ddof=1))
    assert list(res.runs["split_seed"]) == [0, 0, 1, 1]
    assert s.mae_run_std == pytest.approx(np.std(res.runs["mae_mean"], ddof=1))
    assert s.mae_mean == pytest.approx(res.folds["mae"].mean())
    # split seed is ignored by deterministic protocols: one run per model seed
    det = evaluate_seeds(lambda _s: GrandMean(), ratings, "athlete_out", split_seeds=(0, 1, 2))
    assert det.summary.n_runs == 1 and det.summary.split_seeds == (None,)


@needs_real
def test_pooled_spearman_over_runs(ratings):
    from kyokushinai.eval import evaluate_seeds

    res = evaluate_seeds(lambda _s: AthleteMean(), ratings, "pair_out", model_seeds=(0, 1))
    s = res.summary
    assert s.spearman_kind == "pooled_oof" and s.spearman_fold_n == 0
    assert s.spearman_run_n == 2 and s.spearman == pytest.approx(res.runs["spearman"].mean())
    gm = evaluate_seeds(lambda _s: GrandMean(), ratings, "pair_out").summary
    assert isnan(gm.spearman) and gm.spearman_run_n == 0


@needs_real
@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_paired_mae_difference(ratings, protocol):
    from kyokushinai.eval import evaluate_seeds, paired_mae_difference

    kw = {"split_seeds": (0, 1)}
    am = evaluate_seeds(lambda _s: AthleteMean(), ratings, protocol, **kw)
    gm = evaluate_seeds(lambda _s: GrandMean(), ratings, protocol, **kw)
    assert paired_mae_difference(am, am) == (0.0, 0.0, am.summary.mae_fold_n)
    mean, std, n = paired_mae_difference(am, gm)
    diff = am.folds["mae"].to_numpy() - gm.folds["mae"].to_numpy()
    assert n == diff.size and mean == pytest.approx(diff.mean())
    assert std == pytest.approx(np.std(diff, ddof=1))
    # model seeds are averaged per fold before pairing
    twice = evaluate_seeds(lambda _s: AthleteMean(), ratings, protocol, model_seeds=(0, 1), **kw)
    assert paired_mae_difference(twice, gm)[2] == n
    other = evaluate_seeds(lambda _s: GrandMean(), ratings, protocol, split_seeds=(5, 6))
    if protocol == "respondent_grouped":
        with pytest.raises(ValueError):
            paired_mae_difference(am, other)


@needs_real
def test_cli_multi_seed(capsys):
    from kyokushinai.eval import main

    assert main(["--seeds", "0", "1"]) == 0
    out = capsys.readouterr().out
    assert "split seeds=[0, 1]" in out and "mae_run_std" in out


# --- pair_mean baseline and paired comparison --------------------------------------------------


def test_pair_mean_hand_and_applicability():
    from kyokushinai.eval import PairMean, baselines_for

    train = pd.Series({"A1-A2": 4.0, "A1-A3": 3.0})
    np.testing.assert_allclose(PairMean()(train, ("A1-A3", "A1-A2")), [3.0, 4.0])
    with pytest.raises(ValueError):
        PairMean()(train, ("A2-A3",))
    assert PairMean in baselines_for("respondent_grouped")
    assert PairMean not in baselines_for("athlete_out")
    assert PairMean not in baselines_for("pair_out")


def test_pair_mean_respondent_grouped_hand():
    from kyokushinai.eval import PairMean

    # SYNTHETIC: R01 rates pair k with k, R02 with k + 2 -> held-out error is 2 on every pair
    order = {p: k for k, p in enumerate(VALUES)}
    table = synthetic_ratings(
        ATH4, [(1, "R01"), (2, "R02")], lambda r, a, b: order[f"{a}-{b}"] + (0 if r == 1 else 2)
    )
    res = evaluate(PairMean(), table, "respondent_grouped", n_folds=2, seed=0)
    np.testing.assert_allclose(res.folds["mae"], [2.0, 2.0])
    assert res.folds["spearman"].tolist() == pytest.approx([1.0, 1.0])


@needs_real
def test_paired_mae_comparison(ratings):
    from kyokushinai.eval import evaluate_seeds, paired_mae_comparison, paired_mae_difference

    am = evaluate_seeds(lambda _s: AthleteMean(), ratings, "respondent_grouped")
    gm = evaluate_seeds(lambda _s: GrandMean(), ratings, "respondent_grouped")
    c = paired_mae_comparison(am, gm)
    assert (c.mean, c.std, c.n) == paired_mae_difference(am, gm)
    diff = am.folds["mae"].to_numpy() - gm.folds["mae"].to_numpy()
    assert c.wins == int((diff < 0).sum()) and c.n == 25
    per_seed = (am.folds.assign(d=diff)).groupby("split_seed")["d"].mean()
    assert c.seed_min == pytest.approx(per_seed.min())
    assert c.seed_max == pytest.approx(per_seed.max())
    det = paired_mae_comparison(
        evaluate_seeds(lambda _s: AthleteMean(), ratings, "athlete_out"),
        evaluate_seeds(lambda _s: GrandMean(), ratings, "athlete_out"),
    )
    assert det.n == 8 and isnan(det.seed_min) and isnan(det.seed_max)
