"""Tests for exhaustive search. All problems here are SYNTHETIC (hand-made or seeded random)."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from kyokushinai.exhaustive import exhaustive_search, format_bracket, sensitivity, summarize
from kyokushinai.objective import (
    BYE,
    Constraints,
    Problem,
    bracket_size,
    canonical,
    is_feasible,
    n_distinct,
)
from kyokushinai.winprob import K_VALUES

DATA_OK = True
try:
    from kyokushinai.data import load_ratings

    load_ratings()
except Exception:  # noqa: BLE001 - data/anon may be absent
    DATA_OK = False

IDS4 = ("A1", "A2", "A3", "A4")


def _hand_problem(w: np.ndarray | None = None) -> Problem:
    e = np.zeros((4, 4))
    for (i, j), v in {(0, 1): 1, (2, 3): 2, (0, 2): 3, (0, 3): 4, (1, 2): 5, (1, 3): 7}.items():
        e[i, j] = e[j, i] = v
    win = np.full((4, 4), 0.5) if w is None else w
    return Problem(IDS4, e, win, (1.0, 1.0))


def _random_problem(n: int, seed: int) -> Problem:
    rng = np.random.default_rng(seed)
    ids = tuple(f"A{i}" for i in range(1, n + 1))
    e = rng.uniform(1, 5, (n, n))
    e = (e + e.T) / 2
    p = rng.uniform(0.1, 0.9, (n, n))
    win = np.triu(p, 1) + np.triu(1 - p, 1).T
    return Problem(ids, e, win, (1.0,) * (bracket_size(n).bit_length() - 1))


def test_hand_computed_n4():
    table = exhaustive_search(_hand_problem())
    assert len(table) == 3
    assert list(table["bracket"]) == [
        ("A1", "A3", "A2", "A4"),
        ("A1", "A4", "A2", "A3"),
        ("A1", "A2", "A3", "A4"),
    ]
    np.testing.assert_allclose(table["score"], [13.0, 12.25, 7.75])
    np.testing.assert_allclose(table["round_1"], [10.0, 9.0, 3.0])
    assert list(table["rank"]) == [1, 2, 3]
    s = summarize(table)
    assert s["n_brackets"] == 3 and s["n_optimal"] == 1
    assert s["best_bracket"] == ("A1", "A3", "A2", "A4")
    assert s["best_score"] == pytest.approx(13.0)
    assert s["mean"] == pytest.approx(11.0)
    assert s["median"] == pytest.approx(12.25)
    assert s["min"] == pytest.approx(7.75) and s["max"] == pytest.approx(13.0)
    assert s["std"] == pytest.approx(math.sqrt(5.375))
    assert s["gap_best_minus_mean"] == pytest.approx(2.0)
    assert s["gap_best_minus_min"] == pytest.approx(5.25)


def test_n8_random_synthetic():
    problem = _random_problem(8, seed=7)
    table = exhaustive_search(problem)
    assert len(table) == 315
    assert table["bracket"].nunique() == 315
    for row in table.itertuples(index=False):
        assert row.score == pytest.approx(problem.score(row.bracket))
        parts = [getattr(row, f"round_{r}") for r in (1, 2, 3)]
        assert sum(parts) == pytest.approx(row.score)
        assert row.bracket == canonical(row.bracket)
    brute = max(problem.score(b) for b in table["bracket"])
    assert table["score"].iloc[0] == pytest.approx(brute)
    assert table["score"].is_monotonic_decreasing
    assert table["rank"].iloc[0] == 1


def test_constrained_search_n8():
    problem = _random_problem(8, seed=3)
    cons = Constraints(seeds=("A1", "A2", "A3", "A4"))
    table = exhaustive_search(problem, cons)
    assert len(table) == 48
    assert all(is_feasible(b, cons) for b in table["bracket"])


def test_all_equal_enjoyment_gives_all_optimal():
    n = 8
    e = np.full((n, n), 3.0)
    win = np.full((n, n), 0.5)
    ids = tuple(f"A{i}" for i in range(1, n + 1))
    s = summarize(exhaustive_search(Problem(ids, e, win, (1.0, 1.0, 1.0))))
    assert s["n_optimal"] == 315
    assert s["std"] == pytest.approx(0.0, abs=1e-9)
    assert s["best_score"] == pytest.approx(7 * 3.0)
    assert s["gap_best_minus_min"] == pytest.approx(0.0, abs=1e-9)


def test_n16_raises():
    with pytest.raises(ValueError):
        exhaustive_search(_random_problem(16, seed=0))


def test_random_bracket_baseline_equivalence_n4():
    problem = _random_problem(4, seed=11)
    table = exhaustive_search(problem)
    perm_scores = [problem.score(p) for p in itertools.permutations(problem.athletes)]
    assert len(perm_scores) == 24
    assert np.mean(perm_scores) == pytest.approx(summarize(table)["mean"])


def test_format_bracket():
    assert format_bracket(("A1", "A5", "A2", "A7", "A3", "A4", "A6", "A8")) == (
        "((A1 A5) (A2 A7)) ((A3 A4) (A6 A8))"
    )
    assert format_bracket(("A1", BYE, "A3", "A4", "A2", BYE, "A5", "A6")) == (
        "((A1 BYE) (A3 A4)) ((A2 BYE) (A5 A6))"
    )


@pytest.mark.parametrize("n", [3, 5, 6, 7])
def test_exhaustive_search_with_byes(n):
    problem = _random_problem(n, seed=30 + n)
    table = exhaustive_search(problem)
    assert len(table) == n_distinct(n)
    assert table["score"].is_monotonic_decreasing
    cons = Constraints(seeds=("A1", "A2"))
    ctable = exhaustive_search(problem, cons)
    assert not ctable.empty
    assert all(is_feasible(b, cons) for b in ctable["bracket"])
    # Uniform random valid slot assignments (no bye-vs-bye) have the same mean as distinct brackets.
    from kyokushinai.localsearch import random_baseline

    samples = random_baseline(problem, 2_000, seed=40 + n)
    se = samples.std(ddof=1) / np.sqrt(len(samples))
    assert abs(samples.mean() - summarize(table)["mean"]) < 5 * se


@pytest.mark.skipif(not DATA_OK, reason="data/anon not available")
def test_real_data_structure():
    from kyokushinai.objective import real_problem

    assert len(exhaustive_search(real_problem())) == 315
    sens = sensitivity()
    assert len(sens) == 2 * len(K_VALUES) == 8
    assert (sens["regret"] >= 0).all()
    main = sens[(sens["k"] == 2.0) & (sens["weights"] == "equal")].iloc[0]
    assert main["regret"] == pytest.approx(0.0, abs=1e-12)
    assert main["main_best_rank"] == 1
