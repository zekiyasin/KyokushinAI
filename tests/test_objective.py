"""kyokushinai.objective: the single bracket objective, canonical form, enumeration, constraints.

All matrices, strengths, seeds and groups here are SYNTHETIC test values, not real data, except in
the tests marked ``REAL`` (which only check shapes and ranges, never a measured score).
"""

import random
from itertools import permutations, product

import numpy as np
import pandas as pd
import pytest

from kyokushinai.data import ANON_DIR, ATHLETES, first_response_only, load_ratings
from kyokushinai.objective import (
    BYE,
    Constraints,
    MatchNode,
    Problem,
    bracket_size,
    canonical,
    doubling_weights,
    enumerate_brackets,
    expected_enjoyment,
    is_feasible,
    make_problem,
    n_byes,
    n_distinct,
    real_problem,
    survey_enjoyment,
    violations,
)
from kyokushinai.winprob import K_VALUES, win_matrix

REAL = pytest.mark.skipif(not ANON_DIR.exists(), reason="data/anon not generated yet")

IDS4 = ("A1", "A2", "A3", "A4")


def _labelled(arr, ids, diag=np.nan):
    arr = np.array(arr, dtype=float)
    np.fill_diagonal(arr, diag)
    return pd.DataFrame(arr, index=list(ids), columns=list(ids))


def _n4():
    """Synthetic N=4 matrices used in the hand calculation below."""
    e = {("A1", "A2"): 1, ("A1", "A3"): 2, ("A1", "A4"): 3,
         ("A2", "A3"): 4, ("A2", "A4"): 8, ("A3", "A4"): 6}
    w = {("A1", "A2"): 0.6, ("A1", "A3"): 0.7, ("A1", "A4"): 0.8,
         ("A2", "A3"): 0.4, ("A2", "A4"): 0.5, ("A3", "A4"): 0.9}
    E = pd.DataFrame(np.nan, index=list(IDS4), columns=list(IDS4))
    W = E.copy()
    for (a, b), v in e.items():
        E.loc[a, b] = E.loc[b, a] = v
    for (a, b), v in w.items():
        W.loc[a, b] = v
        W.loc[b, a] = 1 - v
    return E, W


def _random_problem(n, seed, weights=None):
    """Synthetic problem with a non-transitive random win matrix."""
    rng = np.random.default_rng(seed)
    ids = [f"A{i}" for i in range(1, n + 1)]
    e = rng.uniform(1, 5, (n, n))
    e = (e + e.T) / 2
    upper = rng.uniform(0.05, 0.95, (n, n))
    w = np.triu(upper, 1) + np.tril(1 - upper.T, -1)
    return make_problem(_labelled(e, ids), _labelled(w, ids), weights)


def _swap(bracket, start, size):
    """Swap the two child subtrees (each ``size`` slots) of the node starting at ``start``."""
    b = list(bracket)
    b[start : start + 2 * size] = b[start + size : start + 2 * size] + b[start : start + size]
    return tuple(b)


def _random_swap(bracket, rng):
    n = len(bracket)
    size = 2 ** rng.randrange(n.bit_length() - 1)
    start = 2 * size * rng.randrange(n // (2 * size))
    return _swap(bracket, start, size)


# ------------------------------------------------------------------ N=4 hand calculation


# Hand calculation (synthetic numbers):
#   E: 12=1, 13=2, 14=3, 23=4, 24=8, 34=6
#   W: p(1>2)=.6, p(1>3)=.7, p(1>4)=.8, p(2>3)=.4, p(2>4)=.5, p(3>4)=.9
#
# (A1,A2 | A3,A4): round 1 = E12 + E34 = 1 + 6 = 7
#   left winner: A1 .6, A2 .4; right winner: A3 .9, A4 .1
#   final = .6*.9*2 + .6*.1*3 + .4*.9*4 + .4*.1*8 = 1.08 + .18 + 1.44 + .32 = 3.02
#   equal weights: 7 + 3.02 = 10.02;  weights (1, 2): 7 + 6.04 = 13.04
# (A1,A3 | A2,A4): round 1 = E13 + E24 = 2 + 8 = 10
#   left: A1 .7, A3 .3; right: A2 .5, A4 .5
#   final = .7*.5*1 + .7*.5*3 + .3*.5*4 + .3*.5*6 = .35 + 1.05 + .6 + .9 = 2.9
#   equal: 12.9;  (1, 2): 10 + 5.8 = 15.8
# (A1,A4 | A2,A3): round 1 = E14 + E23 = 3 + 4 = 7
#   left: A1 .8, A4 .2; right: A2 .4, A3 .6
#   final = .8*.4*1 + .8*.6*2 + .2*.4*8 + .2*.6*6 = .32 + .96 + .64 + .72 = 2.64
#   equal: 9.64;  (1, 2): 7 + 5.28 = 12.28
HAND = {
    ("A1", "A2", "A3", "A4"): (7.0, 3.02),
    ("A1", "A3", "A2", "A4"): (10.0, 2.9),
    ("A1", "A4", "A2", "A3"): (7.0, 2.64),
}


@pytest.mark.parametrize("bracket", list(HAND))
def test_n4_hand_calculation(bracket):
    E, W = _n4()
    r1, final = HAND[bracket]
    assert expected_enjoyment(bracket, E, W) == pytest.approx(r1 + final, abs=1e-12)
    assert expected_enjoyment(bracket, E, W, (1, 2)) == pytest.approx(r1 + 2 * final, abs=1e-12)
    problem = make_problem(E, W, (1.0, 2.0))
    assert problem.breakdown(bracket) == pytest.approx((r1, 2 * final), abs=1e-12)


def test_n4_hand_brackets_are_all_distinct_brackets():
    assert set(enumerate_brackets(IDS4)) == set(HAND)


def test_n2_single_match():
    ids = ("A1", "A2")
    E = _labelled([[0, 3.7], [3.7, 0]], ids)
    W = _labelled([[0, 0.2], [0.8, 0]], ids)
    assert expected_enjoyment(ids, E, W) == pytest.approx(3.7, abs=1e-15)


def test_k_zero_final_is_mean_of_cross_pairs():
    E, _ = _n4()
    W = win_matrix(pd.Series([1.0, 4.0, 2.0, 3.0], index=list(IDS4)), 0.0)
    # (A1,A2 | A3,A4): 7 + (E13 + E14 + E23 + E24) / 4 = 7 + (2 + 3 + 4 + 8) / 4
    assert expected_enjoyment(IDS4, E, W) == pytest.approx(7 + 17 / 4, abs=1e-12)


def _deterministic_total(bracket, e, strength, weights):
    """Total when the stronger athlete always wins (independent, plain simulation)."""
    alive, total, r = list(bracket), 0.0, 0
    while len(alive) > 1:
        nxt = []
        for a, b in zip(alive[::2], alive[1::2], strict=True):
            total += weights[r] * e.loc[a, b]
            nxt.append(a if strength[a] > strength[b] else b)
        alive, r = nxt, r + 1
    return total


@pytest.mark.parametrize("weights", [(1.0, 1.0, 1.0), (1.0, 2.0, 4.0)])
def test_large_k_matches_deterministic_path(weights):
    ids = [f"A{i}" for i in range(1, 9)]
    rng = np.random.default_rng(3)
    strength = pd.Series(np.arange(8) * 0.1 + 1.0, index=ids).sample(frac=1, random_state=4)
    e = rng.uniform(1, 5, (8, 8))
    E = _labelled((e + e.T) / 2, ids)
    problem = make_problem(E, win_matrix(strength, 1e4), weights)
    py_rng = random.Random(5)
    for _ in range(10):
        bracket = tuple(py_rng.sample(ids, 8))
        expected = _deterministic_total(bracket, E, strength, weights)
        assert problem.score(bracket) == pytest.approx(expected, abs=1e-9)


# ------------------------------------------------------------------ independent checks


def _brute_force(problem, bracket):
    """Sum over all 2^(N-1) outcome sequences of P(sequence) * weighted enjoyment."""
    idx = {a: i for i, a in enumerate(problem.athletes)}
    n = len(bracket)
    total = 0.0
    for outcome in product((0, 1), repeat=n - 1):
        alive, prob, value, r, bit = list(bracket), 1.0, 0.0, 0, 0
        while len(alive) > 1:
            nxt = []
            for a, b in zip(alive[::2], alive[1::2], strict=True):
                i, j = idx[a], idx[b]
                value += problem.round_weights[r] * problem.enjoyment[i, j]
                if outcome[bit] == 0:
                    prob *= problem.win[i, j]
                    nxt.append(a)
                else:
                    prob *= problem.win[j, i]
                    nxt.append(b)
                bit += 1
            alive, r = nxt, r + 1
        total += prob * value
    return total


@pytest.mark.parametrize("weights", [None, (1.0, 2.0, 4.0)])
def test_n8_exact_equals_brute_force_over_all_outcomes(weights):
    problem = _random_problem(8, seed=11, weights=weights)
    rng = random.Random(12)
    for _ in range(8):
        bracket = tuple(rng.sample(problem.athletes, 8))
        assert problem.score(bracket) == pytest.approx(_brute_force(problem, bracket), abs=1e-12)


def test_monte_carlo_agrees_with_exact():
    problem = _random_problem(8, seed=21, weights=(1.0, 2.0, 4.0))
    rng = np.random.default_rng(22)
    bracket = tuple(rng.permutation(problem.athletes))
    idx = {a: i for i, a in enumerate(problem.athletes)}
    sims = 20_000
    totals = np.empty(sims)
    for s in range(sims):
        alive, total, r = [idx[a] for a in bracket], 0.0, 0
        while len(alive) > 1:
            nxt = []
            for i, j in zip(alive[::2], alive[1::2], strict=True):
                total += problem.round_weights[r] * problem.enjoyment[i, j]
                nxt.append(i if rng.random() < problem.win[i, j] else j)
            alive, r = nxt, r + 1
        totals[s] = total
    se = totals.std(ddof=1) / np.sqrt(sims)
    assert abs(totals.mean() - problem.score(bracket)) < 5 * se


# ------------------------------------------------------------------ breakdown


def test_breakdown_sums_to_score_and_first_round_is_k_free():
    ids = [f"A{i}" for i in range(1, 9)]
    rng = np.random.default_rng(31)
    e = rng.uniform(1, 5, (8, 8))
    E = _labelled((e + e.T) / 2, ids)
    strength = pd.Series(rng.uniform(1, 5, 8), index=ids)
    bracket = tuple(rng.permutation(ids))
    first = []
    for k in K_VALUES:
        problem = make_problem(E, win_matrix(strength, k), doubling_weights(8))
        parts = problem.breakdown(bracket)
        assert len(parts) == 3
        assert sum(parts) == problem.score(bracket)
        first.append(parts[0])
    expected = sum(E.loc[a, b] for a, b in zip(bracket[::2], bracket[1::2], strict=True))
    assert first == pytest.approx([expected] * len(K_VALUES), abs=1e-12)


def test_score_indices_matches_score():
    problem = _random_problem(16, seed=41)
    rng = np.random.default_rng(42)
    order = rng.permutation(16)
    bracket = tuple(problem.athletes[i] for i in order)
    assert problem.score_indices(order) == problem.score(bracket)


# ------------------------------------------------------------------ symmetry and enumeration


@pytest.mark.parametrize("n", [4, 8, 16, 32])
def test_subtree_swap_invariance(n):
    problem = _random_problem(n, seed=50 + n, weights=doubling_weights(n))
    rng = random.Random(60 + n)
    for _ in range(20):
        bracket = tuple(rng.sample(problem.athletes, n))
        swapped = bracket
        for _ in range(5):
            swapped = _random_swap(swapped, rng)
        assert problem.score(swapped) == pytest.approx(problem.score(bracket), rel=1e-12)
        assert canonical(swapped) == canonical(bracket)
        c = canonical(bracket)
        assert canonical(c) == c
        assert problem.score(c) == pytest.approx(problem.score(bracket), rel=1e-12)


def test_canonical_natural_order():
    # natural order: A2 < A10, so A2's subtree goes left
    assert canonical(("A10", "A3", "A2", "A4")) == ("A2", "A4", "A3", "A10")


def test_n_distinct():
    assert [n_distinct(n) for n in range(2, 9)] == [1, 3, 3, 30, 135, 315, 315]
    assert n_distinct(16) == 638_512_875
    for bad in (0, 1, -2, True):
        with pytest.raises(ValueError):
            n_distinct(bad)
    assert [bracket_size(n) for n in (2, 3, 4, 5, 6, 8, 9)] == [2, 4, 4, 8, 8, 8, 16]
    assert [n_byes(n) for n in (2, 3, 4, 5, 6, 8, 9)] == [0, 1, 0, 3, 2, 0, 7]


@pytest.mark.parametrize("n", [2, 4, 8])
def test_enumerate_is_complete_distinct_and_canonical(n):
    ids = [f"A{i}" for i in range(1, n + 1)]
    brackets = list(enumerate_brackets(ids))
    assert len(brackets) == n_distinct(n)
    assert len(set(brackets)) == len(brackets)
    assert all(canonical(b) == b for b in brackets)
    # every permutation's canonical form is one of them (full check, 8! permutations)
    assert {canonical(p) for p in permutations(ids)} == set(brackets)


def test_enumerate_random_permutations_land_in_set():
    ids = [f"A{i}" for i in range(1, 9)]
    produced = set(enumerate_brackets(reversed(ids)))
    rng = random.Random(70)
    for _ in range(200):
        assert canonical(rng.sample(ids, 8)) in produced


def test_enumerate_is_lazy_for_n16():
    gen = enumerate_brackets([f"A{i}" for i in range(1, 17)])
    first = next(gen)
    assert len(first) == 16 and canonical(first) == first


@pytest.mark.parametrize(
    "bad", [("A1", "A2", "A3"), ("A1", "A1"), ("A1", "A2", "A2", "A3"), ("A1",), ()]
)
def test_bad_bracket_shape(bad):
    with pytest.raises(ValueError):
        canonical(bad)


def test_problem_rejects_bad_inputs():
    E, W = _n4()
    problem = make_problem(E, W)
    with pytest.raises(ValueError):
        problem.score(("A1", "A2", "A3", "A5"))
    with pytest.raises(ValueError):
        problem.score(("A1", "A2", "A3"))
    with pytest.raises(ValueError):
        problem.score(("A1", "A1", "A3", "A4"))
    with pytest.raises(ValueError):
        make_problem(E, W, (1.0,))
    with pytest.raises(ValueError):
        make_problem(E, W, (1.0, -1.0))
    asym = E.copy()
    asym.loc["A1", "A2"] = 9.0
    with pytest.raises(ValueError):
        make_problem(asym, W)
    not_complement = W.copy()
    not_complement.loc["A1", "A2"] = 0.9
    with pytest.raises(ValueError):
        make_problem(E, not_complement)
    with pytest.raises(ValueError):
        make_problem(E.iloc[:1, :1], W.iloc[:1, :1])
    bad_ids = ("A1", "A2", "A3", BYE)
    with pytest.raises(ValueError, match="reserved"):
        Problem(bad_ids, E.to_numpy(), W.to_numpy(), (1.0, 1.0))


def test_problem_arrays_are_read_only():
    problem = make_problem(*_n4())
    with pytest.raises(ValueError):
        problem.enjoyment[0, 1] = 0.0


def test_doubling_weights():
    assert doubling_weights(8) == (1.0, 2.0, 4.0)
    assert doubling_weights(6) == (1.0, 2.0, 4.0)
    assert doubling_weights(2) == (1.0,)


# ------------------------------------------------------------------ byes (synthetic)


def _bye_brute_force(problem: Problem, bracket: tuple[str, ...]) -> float:
    """Exact outcome enumeration over real matches when ``BYE`` slots are present."""
    idx = {a: i for i, a in enumerate(problem.athletes)}

    def eval_round(alive: list[str], r: int) -> float:
        if len(alive) == 1:
            return 0.0
        matches = [(alive[i], alive[i + 1]) for i in range(0, len(alive), 2)]
        total = 0.0
        # Enumerate binary choices only for real-vs-real matches; real beats BYE with p=1.
        real_indices = [k for k, (a, b) in enumerate(matches) if a != BYE and b != BYE]
        for choices in product((0, 1), repeat=len(real_indices)):
            choice_map = dict(zip(real_indices, choices, strict=True))
            prob = 1.0
            round_val = 0.0
            nxt: list[str] = []
            for k, (a, b) in enumerate(matches):
                if a == BYE:
                    nxt.append(b)
                elif b == BYE:
                    nxt.append(a)
                else:
                    ia, ib = idx[a], idx[b]
                    round_val += problem.round_weights[r] * problem.enjoyment[ia, ib]
                    if choice_map[k] == 0:
                        prob *= problem.win[ia, ib]
                        nxt.append(a)
                    else:
                        prob *= problem.win[ib, ia]
                        nxt.append(b)
            total += prob * (round_val + eval_round(nxt, r + 1))
        return total

    return eval_round(list(bracket), 0)


def test_n3_bye_hand_calculation():
    ids = ("A1", "A2", "A3")
    E = _labelled([[0, 2.0, 5.0], [2.0, 0, 4.0], [5.0, 4.0, 0]], ids)
    W = _labelled([[0, 0.7, 0.4], [0.3, 0, 0.8], [0.6, 0.2, 0]], ids)
    # Bracket: (A1, BYE | A2, A3)
    # Round 1: A1 has bye (0), A2 vs A3 (E23 = 4.0). A1 advances prob 1; A2 0.8, A3 0.2.
    # Final: 0.8 * E12 + 0.2 * E13 = 0.8*2.0 + 0.2*5.0 = 2.6.
    p_eq = make_problem(E, W)
    assert p_eq.n == 3 and p_eq.n_slots == 4 and p_eq.n_byes == 1 and p_eq.n_matches == 2
    assert p_eq.breakdown(("A1", BYE, "A2", "A3")) == pytest.approx((4.0, 2.6), abs=1e-12)
    assert p_eq.score(("BYE", "A1", "A3", "A2")) == pytest.approx(6.6, abs=1e-12)
    p_dbl = make_problem(E, W, doubling_weights(3))
    assert p_dbl.breakdown(("A1", BYE, "A2", "A3")) == pytest.approx((4.0, 5.2), abs=1e-12)


@pytest.mark.parametrize("n", [3, 5, 6, 7])
def test_bye_objective_matches_brute_force_and_enumerates_cleanly(n):
    weights = (1.0, 1.5, 2.5) if n > 4 else (1.0, 2.0)
    problem = _random_problem(n, seed=100 + n, weights=weights)
    brackets = list(enumerate_brackets(problem.athletes))
    assert len(brackets) == n_distinct(n)
    assert len(set(brackets)) == len(brackets)
    for b in brackets[:30]:
        assert canonical(b) == b
        for i in range(0, len(b), 2):
            assert not (b[i] == BYE and b[i + 1] == BYE)
            if BYE in b[i : i + 2]:
                assert b[i + 1] == BYE
        assert problem.score(b) == pytest.approx(_bye_brute_force(problem, b), abs=1e-12)
        order = problem.indices(b)
        assert problem.bracket_from_indices(order) == b
        assert problem.score_indices(order) == pytest.approx(problem.score(b), abs=1e-12)


def test_bye_validation_rejects_bye_vs_bye_and_wrong_count():
    problem = _random_problem(3, seed=201)
    for bad in (("A1", "A2", BYE, BYE), (BYE, BYE, "A1", "A2"), ("A1", BYE, "A2", BYE)):
        with pytest.raises(ValueError):
            canonical(bad)
        with pytest.raises(ValueError):
            problem.score(bad)
        with pytest.raises(ValueError):
            problem.indices(bad)


def test_seed_bye_priority_and_swap_invariance():
    # N=6 -> M=8, B=2. Seeds 1..4 must occupy separate quarters AND seeds 1..2 get the 2 byes.
    cons = Constraints(
        seeds=("A1", "A2", "A3", "A4"),
        groups={"A3": "c1", "A5": "c1"},
    )
    ok = ("A1", BYE, "A3", "A6", "A2", BYE, "A4", "A5")
    assert violations(ok, cons) == ()
    # A6 gets a bye instead of A2 -> violates seed #2 bye priority
    no_bye_for_seed2 = ("A1", BYE, "A3", "A5", "A2", "A4", "A6", BYE)
    assert "seed #2 A2 must receive a first-round bye" in violations(no_bye_for_seed2, cons)

    # N=5 -> M=8, B=3. Only 2 seeds: A1 and A2 must get 2 of the 3 byes; 3rd bye is free.
    two_seeds = Constraints(seeds=("A1", "A2"))
    assert is_feasible(("A1", BYE, "A3", BYE, "A2", BYE, "A4", "A5"), two_seeds)
    assert is_feasible(("A1", BYE, "A3", "A4", "A2", BYE, "A5", BYE), two_seeds)
    assert not is_feasible(("A1", "A4", "A3", BYE, "A2", BYE, "A5", BYE), two_seeds)

    # Subtree-swap invariance under byes + seeds + groups
    rng = random.Random(303)
    b = ("BYE", "A1", "A3", "A6", "BYE", "A2", "A5", "A4")
    v0 = violations(b, cons)
    for _ in range(10):
        sw = _random_swap(b, rng)
        assert violations(sw, cons) == v0
        assert violations(canonical(sw), cons) == v0


# ------------------------------------------------------------------ constraints (synthetic labels)


IDS8 = tuple(f"A{i}" for i in range(1, 9))


def test_no_constraints_always_feasible():
    for bracket in enumerate_brackets(IDS4):
        assert is_feasible(bracket, Constraints())


def test_seed_halves_and_quarters():
    seeds = Constraints(seeds=("A1", "A2", "A3", "A4"))  # synthetic seed list
    ok = ("A1", "A5", "A3", "A6", "A2", "A7", "A4", "A8")
    assert violations(ok, seeds) == ()
    same_half = ("A1", "A5", "A2", "A6", "A3", "A7", "A4", "A8")
    assert violations(same_half, seeds) == (
        "seed #1 A1 and seed #2 A2 share a subtree of size 4",
    )
    same_quarter = ("A1", "A5", "A2", "A6", "A3", "A4", "A7", "A8")
    assert violations(same_quarter, seeds) == (
        "seed #1 A1 and seed #2 A2 share a subtree of size 4",
        "seed #3 A3 and seed #4 A4 share a subtree of size 2",
    )
    # seeds 3/4 only need to avoid seeds 1/2's quarter, not a particular half
    assert is_feasible(("A1", "A5", "A4", "A6", "A2", "A7", "A3", "A8"), seeds)


def test_three_seeds_and_two_seeds():
    three = Constraints(seeds=("A1", "A2", "A3"))
    assert is_feasible(("A1", "A5", "A3", "A6", "A2", "A7", "A4", "A8"), three)
    assert violations(("A1", "A3", "A5", "A6", "A2", "A7", "A4", "A8"), three) == (
        "seed #1 A1 and seed #3 A3 share a subtree of size 2",
    )
    two = Constraints(seeds=("A1", "A2"))
    assert is_feasible(("A1", "A2", "A3", "A4"), Constraints(seeds=("A1", "A3")))
    assert not is_feasible(("A1", "A2", "A3", "A4"), two)


def test_seed_count_matches_standard_seeding_n8():
    # Hand count over distinct brackets: each seed 1-4 gets its own quarter and one partner from
    # A5-A8 (4! = 24 ways); seed 1's half then holds seed 3 or seed 4 (2 ways) -> 48.
    seeds = Constraints(seeds=("A1", "A2", "A3", "A4"))
    assert sum(is_feasible(b, seeds) for b in enumerate_brackets(IDS8)) == 48


def test_groups_first_round():
    clubs = Constraints(groups={"A1": "club_x", "A2": "club_x", "A3": "club_y"})  # synthetic
    assert violations(("A1", "A2", "A3", "A4"), clubs) == (
        "first-round match A1 vs A2: both in group 'club_x'",
    )
    assert is_feasible(("A1", "A3", "A2", "A4"), clubs)
    # meeting later (final) is allowed under the minimal rule
    assert is_feasible(("A1", "A4", "A2", "A3"), clubs)


def test_overcrowded_group_is_infeasible_everywhere():
    clubs = Constraints(groups={"A1": "g", "A2": "g", "A3": "g"})  # 3 > N/2 = 2
    for bracket in enumerate_brackets(IDS4):
        found = violations(bracket, clubs)
        assert "group 'g' has 3 members but only 2 first-round matches: no bracket can " \
            "separate them" in found
        assert not is_feasible(bracket, clubs)


def test_unknown_athletes_in_constraints():
    with pytest.raises(ValueError):
        violations(IDS4, Constraints(seeds=("A9",)))
    with pytest.raises(ValueError):
        violations(IDS4, Constraints(groups={"A9": "g"}))
    with pytest.raises(ValueError):
        Constraints(seeds=("A1", "A1"))


def test_constraints_invariant_under_subtree_swaps():
    cons = Constraints(
        seeds=("A3", "A6", "A1", "A8"),
        groups={"A1": "g1", "A2": "g1", "A4": "g2", "A5": "g2", "A7": "g2"},
    )
    rng = random.Random(81)
    n_feasible = 0
    for _ in range(200):
        bracket = tuple(rng.sample(IDS8, 8))
        swapped = bracket
        for _ in range(4):
            swapped = _random_swap(swapped, rng)
        v = violations(bracket, cons)
        assert violations(swapped, cons) == v
        assert violations(canonical(bracket), cons) == v
        n_feasible += not v
    assert 0 < n_feasible < 200


# ------------------------------------------------------------------ real data (shapes only)


@REAL
@pytest.mark.parametrize("k", K_VALUES)
def test_real_problem_shapes(k):
    problem = real_problem(k)
    assert isinstance(problem, Problem)
    assert problem.athletes == ATHLETES
    off = ~np.eye(8, dtype=bool)
    e = problem.enjoyment
    assert np.array_equal(e, e.T)
    assert ((e[off] >= 1) & (e[off] <= 5)).all()
    assert np.allclose((problem.win + problem.win.T)[off], 1.0)
    assert problem.round_weights == (1.0, 1.0, 1.0)


@REAL
def test_real_problem_options():
    assert real_problem(round_weights=doubling_weights(8)).round_weights == (1.0, 2.0, 4.0)
    first = survey_enjoyment(first_response_only(load_ratings()))
    assert first.shape == (8, 8)
    problem = real_problem(ratings=first_response_only(load_ratings()))
    assert np.array_equal(
        problem.enjoyment[~np.eye(8, dtype=bool)], first.to_numpy()[~np.eye(8, dtype=bool)]
    )


@pytest.mark.parametrize(
    ("n", "bracket", "weights"),
    [
        (4, ("A1", "A3", "A2", "A4"), (1.0, 1.0)),
        (6, ("A1", BYE, "A3", "A4", "A2", BYE, "A5", "A6"), (1.0, 2.0, 4.0)),
        (8, ("A1", "A2", "A4", "A7", "A3", "A5", "A6", "A8"), (1.0, 1.0, 1.0)),
        (8, ("A1", "A2", "A4", "A7", "A3", "A5", "A6", "A8"), (1.0, 2.0, 4.0)),
    ],
)
def test_tree_nodes_match_breakdown_and_sum_to_one(n, bracket, weights):
    problem = _random_problem(n, seed=400 + n, weights=weights)
    rounds = problem.tree_nodes(bracket)
    assert len(rounds) == problem.n_rounds
    per_round = [sum(node.weighted_enjoyment for node in rnd) for rnd in rounds]
    assert per_round == pytest.approx(list(problem.breakdown(bracket)), abs=1e-12)
    for rnd in rounds:
        for node in rnd:
            assert isinstance(node, MatchNode)
            assert sum(p for _, p in node.advance_probs) == pytest.approx(1.0, abs=1e-12)
            if node.is_bye:
                assert node.round_index == 1
                assert node.expected_enjoyment == 0.0
                assert node.weighted_enjoyment == 0.0
