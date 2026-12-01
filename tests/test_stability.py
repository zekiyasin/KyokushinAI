"""kyokushinai.stability. Ratings, attributes and results here are SYNTHETIC (built in the test),
except tests marked REAL, which check plumbing and exactness only (no measured number)."""

from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from kyokushinai import stability
from kyokushinai.data import ANON_DIR, ATHLETES, ATTRIBUTE_COLUMNS, pair_id
from kyokushinai.objective import doubling_weights, make_problem, real_problem
from kyokushinai.stability import (
    K_GRID,
    cluster_sums,
    k_scan,
    linear_scores,
    pair_means,
    ranks,
    run,
)
from kyokushinai.winprob import win_matrix

REAL = pytest.mark.skipif(not ANON_DIR.exists(), reason="data/anon not generated yet")
PAIRS = [(a, b) for a, b in combinations(ATHLETES, 2)]


def _ratings(responses_per_respondent, base, noise_sd, seed):
    """Synthetic ratings for A1-A8: rating = base[pair] + N(0, noise_sd) per response."""
    rng = np.random.default_rng(seed)
    rows, rid = [], 0
    for r, n_resp in enumerate(responses_per_respondent, start=1):
        for _ in range(n_resp):
            rid += 1
            for p, (a, b) in enumerate(PAIRS):
                rows.append((rid, f"R{r:02d}", a, b, pair_id(a, b),
                             float(base[p] + rng.normal(0, noise_sd))))
    return pd.DataFrame(rows, columns=["response_id", "respondent_id", "athlete_a", "athlete_b",
                                       "pair_id", "rating"])


def _side_tables(seed):
    """Synthetic attribute (4 raters) and result tables for A1-A8."""
    rng = np.random.default_rng(seed)
    level = rng.uniform(1.5, 4.5, len(ATHLETES))
    attr = []
    for i, a in enumerate(ATHLETES):
        for e in range(1, 5):
            vals = np.clip(np.round(level[i] + rng.normal(0, 0.7, 6)), 1, 5).astype(int)
            attr.append({"athlete_id": a, "rater_id": f"E{e:02d}",
                         **dict(zip(ATTRIBUTE_COLUMNS, vals, strict=True))})
    results = pd.DataFrame({"athlete_id": list(ATHLETES), "year": 2024, "rank": 1,
                            "weight_kg": 70.0, "age_category": "senior"})
    return pd.DataFrame(attr), results


def _random_problem(seed, weights=None):
    rng = np.random.default_rng(seed)
    e = rng.uniform(1, 5, (8, 8))
    e = (e + e.T) / 2
    np.fill_diagonal(e, np.nan)
    enjoyment = pd.DataFrame(e, index=list(ATHLETES), columns=list(ATHLETES))
    strength = pd.Series(rng.uniform(1, 5, 8), index=list(ATHLETES))
    return make_problem(enjoyment, win_matrix(strength, 2.0), weights), enjoyment


@pytest.mark.parametrize("weights", [None, doubling_weights(8)])
def test_linear_map_equals_problem_score(weights):
    problem, enjoyment = _random_problem(1, weights)
    linear = linear_scores(problem)
    assert linear.coef.shape == (315, 28)
    e = np.array([enjoyment.loc[a, b] for a, b in PAIRS])
    assert linear.pair_ids == tuple(pair_id(a, b) for a, b in PAIRS)
    direct = np.array([problem.score(b) for b in linear.brackets])
    np.testing.assert_allclose(linear.scores(e), direct, rtol=0, atol=1e-12)


@REAL
def test_linear_map_equals_problem_score_real():
    problem = real_problem()
    linear = linear_scores(problem)
    e = np.array([problem.enjoyment[i, j] for i, j in combinations(range(8), 2)])
    direct = np.array([problem.score(b) for b in linear.brackets])
    np.testing.assert_allclose(linear.scores(e), direct, rtol=0, atol=1e-12)


def test_cluster_resampling_keeps_respondents_together():
    ratings = _ratings([3, 1, 2, 1], np.full(28, 3.0), 1.0, seed=2)
    pair_ids = tuple(pair_id(a, b) for a, b in PAIRS)
    resp, sums, counts = cluster_sums(ratings, pair_ids)
    assert resp == ("R01", "R02", "R03", "R04")
    assert counts.tolist() == [3, 1, 2, 1]
    # draw R01 twice and R03 once: mean over the concatenated rows of those respondents
    weights = np.array([2, 0, 1, 0])
    rows = pd.concat([ratings[ratings.respondent_id == "R01"]] * 2
                     + [ratings[ratings.respondent_id == "R03"]])
    expected = rows.groupby("pair_id")["rating"].mean().loc[list(pair_ids)].to_numpy()
    np.testing.assert_allclose(pair_means(weights, sums, counts)[0], expected, atol=1e-12)
    # all-ones weights give the plain pair means
    full = ratings.groupby("pair_id")["rating"].mean().loc[list(pair_ids)].to_numpy()
    np.testing.assert_allclose(pair_means(np.ones(4), sums, counts)[0], full, atol=1e-12)


def test_ranks_with_ties():
    scores = np.array([[3.0, 1.0, 3.0, 2.0]])
    assert ranks(scores, 0).tolist() == [1]
    assert ranks(scores, 2).tolist() == [1]
    assert ranks(scores, 3).tolist() == [3]
    assert ranks(scores, 1).tolist() == [4]


def _run(ratings, seed=0, n=60):
    attributes, results = _side_tables(3)
    return run(seed, n, n, 10, ratings=ratings, attributes=attributes, results=results)


def test_deterministic_and_seed_dependent():
    ratings = _ratings([1] * 12 + [2, 3], np.random.default_rng(4).uniform(2, 4, 28), 1.0, 5)
    a, b, c = _run(ratings, 0), _run(ratings, 0), _run(ratings, 1)
    assert a["bootstrap"] == b["bootstrap"] and a["split"] == b["split"]
    assert a["rater"] == b["rater"]
    assert a["bootstrap"] != c["bootstrap"]
    assert a["jackknife"] == c["jackknife"]  # deterministic, no randomness


def test_noise_free_ratings_give_a_stable_optimum():
    base = np.random.default_rng(6).uniform(1, 5, 28)
    out = _run(_ratings([1] * 10, base, 0.0, 7))
    boot = out["bootstrap"]
    assert boot["share_main_optimal"] == 1.0 and boot["n_distinct_optima"] == 1
    assert boot["regret"]["max"] == pytest.approx(0.0, abs=1e-12)
    assert out["jackknife"]["n_main_optimal"] == 10
    assert out["split"]["out_of_sample_rank"]["max"] == 1.0
    assert out["split"]["share_out_of_sample_le_0"] == 0.0


def test_pure_noise_ratings_give_scattered_optima():
    out = _run(_ratings([1] * 20, np.full(28, 3.0), 1.0, 8), n=200)
    boot = out["bootstrap"]
    assert boot["share_main_optimal"] < 0.5
    assert boot["n_distinct_optima"] > 5
    # choosing on noise does not carry over: out-of-sample gain is not systematically positive
    assert out["split"]["in_sample"]["mean"] > out["split"]["out_of_sample"]["mean"]


def test_k_scan_structure():
    _, enjoyment = _random_problem(9)
    strength = pd.Series(np.random.default_rng(10).uniform(1, 5, 8), index=list(ATHLETES))
    table = k_scan(enjoyment, strength)
    assert table["k"].tolist() == list(K_GRID)
    assert not table["changed"].iloc[0]
    main_row = table[table["k"] == 2.0].iloc[0]
    assert main_row["main_rank"] == 1 and main_row["regret"] == 0.0
    assert (table["regret"] >= 0).all()


def test_report_text_synthetic():
    text = stability.report(_run(_ratings([1] * 8, np.full(28, 3.0), 1.0, 11), n=20))
    for needle in ("not a significance test", "ASSUMED win model", "NOT comparable",
                   "Respondent cluster bootstrap", "Split half", "jackknife", "rater bootstrap"):
        assert needle in text


@REAL
def test_cli_smoke_real(capsys):
    stability.main(["--boot", "20", "--splits", "20", "--rater-boot", "5",
                    "--first-response-only"])
    out = capsys.readouterr().out
    assert "first response per respondent" in out and "42 respondents" in out
