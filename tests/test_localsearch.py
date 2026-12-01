"""kyokushinai.localsearch. All problems and constraints are SYNTHETIC unless marked REAL; no
measured real-data number is asserted anywhere."""

from collections import deque

import numpy as np
import pytest

from kyokushinai import localsearch
from kyokushinai.data import ANON_DIR
from kyokushinai.exhaustive import exhaustive_search, summarize
from kyokushinai.localsearch import (
    SOLVERS,
    BudgetedObjective,
    BudgetExhausted,
    hill_climb,
    paired_difference,
    random_search,
    run_part_a,
    run_part_b,
    simulated_annealing,
    summarize_part_b,
    swap_neighbours,
)
from kyokushinai.objective import (
    Constraints,
    Problem,
    canonical,
    enumerate_brackets,
    is_feasible,
    n_distinct,
)
from kyokushinai.synthetic import SyntheticSpec, generate, synthetic_constraints

REAL = pytest.mark.skipif(not ANON_DIR.exists(), reason="data/anon not generated yet")
NAMES = list(SOLVERS)


def _problem(n, seed=0):
    return generate(SyntheticSpec(n=n, seed=seed)).problem()


# ------------------------------------------------------------------ budget wrapper


def test_wrapper_refuses_calls_beyond_budget():
    problem = _problem(8)
    obj = BudgetedObjective(problem, 2)
    obj.evaluate(np.arange(8))
    obj.evaluate(np.arange(8)[::-1])
    with pytest.raises(BudgetExhausted):
        obj.evaluate(np.arange(8))
    assert obj.evaluations == 2 and obj.remaining == 0
    with pytest.raises(ValueError):
        BudgetedObjective(problem, 0)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("budget", [1, 2, 7, 60])
def test_budget_respected_and_history_monotone(name, budget):
    problem = _problem(16, seed=1)
    calls = []
    original = problem.score_indices

    class Spy:
        """Counts every objective call made through any path."""

        def __getattr__(self, attr):
            return getattr(problem, attr)

        def score_indices(self, order):
            calls.append(1)
            return original(order)

    res = SOLVERS[name](Spy(), budget, seed=3)
    assert res.evaluations == budget == len(calls)
    evals = [e for e, _ in res.history]
    scores = [s for _, s in res.history]
    assert evals == sorted(evals) and len(set(evals)) == len(evals)
    assert all(b > a for a, b in zip(scores, scores[1:], strict=False))
    assert evals[-1] <= budget
    assert res.score == pytest.approx(scores[-1], abs=1e-9)


@pytest.mark.parametrize("name", NAMES)
def test_returned_score_is_the_objective_of_the_canonical_bracket(name):
    problem = _problem(32, seed=2)
    res = SOLVERS[name](problem, 300, seed=4)
    assert res.bracket == canonical(res.bracket)
    assert res.score == problem.score(res.bracket)
    assert res.solver == name and res.seed == 4 and res.budget == 300


# ------------------------------------------------------------------ determinism


@pytest.mark.parametrize("name", NAMES)
def test_same_seed_same_result_different_seed_different_path(name):
    problem = _problem(16, seed=5)
    a = SOLVERS[name](problem, 400, seed=7)
    b = SOLVERS[name](problem, 400, seed=7)
    c = SOLVERS[name](problem, 400, seed=8)
    assert a == b
    assert a.history != c.history


# ------------------------------------------------------------------ finds the optimum


@pytest.mark.parametrize("name", NAMES)
def test_sanity_budget_far_above_315_n8(name):
    """Sanity only: with budget 2000 >> 315 even random search finds the optimum. This checks
    that each solver searches and reports correctly, not that it searches well."""
    problem = _problem(8, seed=9)
    best = summarize(exhaustive_search(problem))["best_score"]
    for seed in range(3):
        res = SOLVERS[name](problem, 2_000, seed)
        assert res.score == pytest.approx(best, abs=1e-12)


@pytest.mark.parametrize("name", NAMES)
def test_finds_optimum_n4_always(name):
    for inst in range(3):
        problem = _problem(4, seed=inst)
        best = summarize(exhaustive_search(problem))["best_score"]
        for seed in range(5):
            assert SOLVERS[name](problem, 30, seed).score == pytest.approx(best, abs=1e-12)


def _line_matching_problem(n=16, seed=0):
    """Synthetic, hand-built problem whose optimum is known from its structure.

    Athletes sit at shuffled positions 0..n-1 on a line; E[a, b] = 5 - 0.01 * (pos_a - pos_b)^2;
    only round 1 counts (weights (1, 0, ...)). The score is then the weight of the first-round
    perfect matching. Any crossing or nested pair of matches can be improved by re-pairing (one
    swap), and a matching with neither pairs adjacent positions, so every local optimum of the
    swap neighbourhood is global and the optimum is (n / 2) * (5 - 0.01).
    """
    rng = np.random.default_rng(seed)
    pos = rng.permutation(n).astype(float)
    ids = tuple(f"S{i:02d}" for i in range(1, n + 1))
    e = 5 - 0.01 * (pos[:, None] - pos[None, :]) ** 2
    weights = (1.0,) + (0.0,) * (n.bit_length() - 2)
    problem = Problem(ids, e, np.full((n, n), 0.5), weights)
    return problem, (n / 2) * (5 - 0.01)


def test_hill_climb_reaches_known_optimum_where_random_search_does_not():
    problem, optimum = _line_matching_problem()
    for seed in range(5):
        assert hill_climb(problem, 500, seed).score == pytest.approx(optimum, abs=1e-12)
        # 15!! = 2 027 025 matchings: 500 random draws stay clearly below the optimum
        assert random_search(problem, 500, seed).score < optimum - 0.1


# ------------------------------------------------------------------ neighbourhood


def test_neighbour_count_and_no_same_match_swap():
    assert [len(swap_neighbours(n)) for n in (4, 8, 16, 64)] == [2, 20, 104, 1952]
    for n in (4, 8, 64):
        pairs = swap_neighbours(n)
        assert len(pairs) == n * (n - 1) // 2 - n
        assert ((pairs[:, 0] // 2) != (pairs[:, 1] // 2)).all()


def _neighbours(bracket):
    out = []
    for i, j in swap_neighbours(len(bracket)):
        b = list(bracket)
        b[i], b[j] = b[j], b[i]
        out.append(canonical(b))
    return out


@pytest.mark.parametrize("n", [4, 8, 16, 32])
def test_neighbours_are_distinct_and_different_from_start(n):
    ids = [f"S{i:02d}" for i in range(1, n + 1)]
    rng = np.random.default_rng(10 + n)
    for _ in range(10):
        bracket = canonical(rng.permutation(ids))
        nbs = _neighbours(bracket)
        assert len(set(nbs)) == len(nbs) == n * (n - 1) // 2 - n
        assert bracket not in nbs


def test_all_315_brackets_reachable_by_swaps():
    ids = tuple(f"S{i}" for i in range(1, 9))
    start = canonical(ids)
    seen, queue = {start}, deque([start])
    while queue:
        for nb in _neighbours(queue.popleft()):
            if nb not in seen:
                seen.add(nb)
                queue.append(nb)
    assert len(seen) == n_distinct(8) == 315
    assert seen == set(enumerate_brackets(ids))


# ------------------------------------------------------------------ constraints (synthetic)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("n", [8, 16])
def test_constrained_search_returns_feasible(name, n):
    instance = generate(SyntheticSpec(n=n, seed=11))
    cons = synthetic_constraints(instance, n_seeds=4, n_groups=4, seed=0)
    res = SOLVERS[name](instance.problem(), 200, seed=1, constraints=cons)
    assert is_feasible(res.bracket, cons)
    assert res.evaluations == 200


def test_constrained_optimum_n8():
    instance = generate(SyntheticSpec(n=8, seed=12))
    problem = instance.problem()
    cons = synthetic_constraints(instance, n_seeds=2, n_groups=4, seed=0)
    best = summarize(exhaustive_search(problem, cons))["best_score"]
    for name in NAMES:
        assert SOLVERS[name](problem, 1_000, 0, cons).score == pytest.approx(best, abs=1e-12)


def test_infeasible_constraints_raise_clear_error():
    problem = _problem(4)
    a = problem.athletes
    crowded = Constraints(groups={a[0]: "g", a[1]: "g", a[2]: "g"})
    with pytest.raises(ValueError, match="no feasible bracket exists"):
        hill_climb(problem, 10, 0, crowded)
    # Seeds a0, a1 must be in different halves, so a0 meets a2 or a3 and a1 meets the other.
    # Groups {a0, a2} and {a1, a3}: a0-a2 is forbidden, a0-a3 / a1-a2 is the single feasible one.
    one = Constraints(seeds=(a[0], a[1]), groups={a[0]: "g", a[2]: "g", a[1]: "h", a[3]: "h"})
    only = canonical((a[0], a[3], a[1], a[2]))
    assert [b for b in enumerate_brackets(a) if is_feasible(b, one)] == [only]
    for name in NAMES:
        assert SOLVERS[name](problem, 10, 0, one).bracket == only


def test_infeasible_neighbours_do_not_cost_budget():
    instance = generate(SyntheticSpec(n=16, seed=13))
    cons = synthetic_constraints(instance, n_seeds=8, n_groups=2, seed=1)
    res = simulated_annealing(instance.problem(), 150, 0, cons)
    assert res.evaluations == 150 and is_feasible(res.bracket, cons)


def test_bad_seed():
    with pytest.raises(ValueError):
        random_search(_problem(4), 5, -1)


def test_distinct_tracking():
    problem = _problem(8, seed=15)
    res = random_search(problem, 150, 0, track_distinct=True)
    assert 1 <= res.distinct <= min(150, 315)
    assert random_search(problem, 150, 0).distinct is None
    # tracking must not change the search itself
    assert random_search(problem, 150, 0).history == res.history
    assert hill_climb(problem, 1_000, 0, track_distinct=True).distinct <= 315


def test_solver_stream_is_labelled():
    a = localsearch.solver_rng(3).random(4)
    assert not np.array_equal(a, np.random.default_rng(3).random(4))
    assert np.array_equal(a, localsearch.solver_rng(3).random(4))


def test_paired_difference():
    import pandas as pd

    runs = pd.DataFrame(
        {"n": 16, "budget": 10, "instance": [0, 0, 0, 0], "seed": [0, 1, 0, 1],
         "solver": ["a", "a", "b", "b"], "score": [3.0, 1.0, 2.0, 1.0]}
    )
    out = paired_difference(runs, "a", "b").iloc[0]
    assert out["diff_mean"] == 0.5 and out["better"] == 1 and out["ties"] == 1
    assert out["worse"] == 0 and out["runs"] == 2


# ------------------------------------------------------------------ experiment plumbing (smoke)


def test_part_b_smoke_and_summary():
    base, runs = run_part_b(ns=(16,), instances=(0, 1), seeds=(0, 1), budgets=(40,),
                            baseline_samples=30)
    assert len(base) == 2 and (base["label"].str.startswith("synthetic")).all()
    assert len(runs) == 2 * 2 * 3
    assert (runs["evaluations"] == 40).all()
    summ = summarize_part_b(runs)
    assert set(summ["solver"]) == set(NAMES)
    rs = summ[summ["solver"] == "random_search"]
    assert rs["diff_mean"].isna().all()
    hc = summ[summ["solver"] == "hill_climb"].iloc[0]
    assert hc["runs"] == 4 and 0 <= hc["wins"] + hc["ties"] <= 4


def test_part_a_smoke_synthetic():
    summary, runs = run_part_a(_problem(8, seed=14), budgets=(10,), seeds=(0, 1))
    assert len(runs) == 3 * 2
    assert (runs["gap"] >= 0).all() and (runs["rank"] >= 1).all()
    assert (runs["optimal"] == (runs["rank"] == 1)).all()
    assert (runs["distinct"] >= 1).all() and (runs["distinct"] <= 10).all()
    assert summary["n_brackets"] == 315


def test_cli_smoke_b(monkeypatch, capsys):
    monkeypatch.setattr(localsearch, "PART_B_NS", (16,))
    monkeypatch.setattr(localsearch, "BASELINE_SAMPLES", 20)
    original = localsearch.run_part_b
    monkeypatch.setattr(
        localsearch, "run_part_b",
        lambda: original(ns=(16,), instances=(0,), seeds=(0,), budgets=(30,),
                         baseline_samples=20),
    )
    localsearch.main(["--part", "B"])
    out = capsys.readouterr().out
    assert "SYNTHETIC" in out and "UNKNOWN" in out and "not independent" in out
    assert "untuned annealing schedule" in out and "simulated_annealing - hill_climb" in out
    assert "ASSUMPTION" in out


@REAL
def test_cli_smoke_a_real(monkeypatch, capsys):
    monkeypatch.setattr(localsearch, "PART_A_SEEDS", (0,))
    original = localsearch.run_part_a
    monkeypatch.setattr(localsearch, "run_part_a",
                        lambda problem: original(problem, budgets=(5,), seeds=(0,)))
    localsearch.main(["--part", "A", "--first-response-only"])
    out = capsys.readouterr().out
    assert "Part A" in out and "first response" in out and "exhaustive search is exact" in out
    assert "re-evaluations count against the budget" in out


# ------------------------------------------------------------------ byes in local search


def _bye_problem(n: int, seed: int = 0) -> Problem:
    rng = np.random.default_rng(seed)
    ids = tuple(f"P{i:02d}" for i in range(1, n + 1))
    e = rng.uniform(1, 5, (n, n))
    e = (e + e.T) / 2
    p = rng.uniform(0.1, 0.9, (n, n))
    win = np.triu(p, 1) + np.triu(1 - p, 1).T
    n_rounds = (n - 1).bit_length()
    return Problem(ids, e, win, (1.0,) * n_rounds)


@pytest.mark.parametrize("n", [5, 6])
def test_bye_neighbours_distinct_and_reachable(n):
    problem = _bye_problem(n, seed=60 + n)
    space = localsearch._Space(problem, None, localsearch.solver_rng(0))
    start = problem.indices(next(enumerate_brackets(problem.athletes)))
    seen = {canonical(problem.bracket_from_indices(start))}
    queue = deque([start])
    while queue:
        cur = queue.popleft()
        nbs = space._bye_neighbours(cur)
        nb_canons = [canonical(problem.bracket_from_indices(nb)) for nb in nbs]
        assert len(nb_canons) == len(set(nb_canons))
        assert canonical(problem.bracket_from_indices(cur)) not in nb_canons
        for nb, c in zip(nbs, nb_canons, strict=True):
            if c not in seen:
                seen.add(c)
                queue.append(nb)
    assert len(seen) == n_distinct(n)


def test_bye_constrained_reachability_n5():
    problem = _bye_problem(5, seed=71)
    cons = Constraints(seeds=problem.athletes[:3])
    feasible = {b for b in enumerate_brackets(problem.athletes) if is_feasible(b, cons)}
    space = localsearch._Space(problem, cons, localsearch.solver_rng(0))
    start = space.random_bracket()
    seen = {canonical(problem.bracket_from_indices(start))}
    queue = deque([start])
    while queue:
        for nb in space._bye_neighbours(queue.popleft()):
            c = canonical(problem.bracket_from_indices(nb))
            if c not in seen:
                seen.add(c)
                queue.append(nb)
    assert seen == feasible


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("n", [5, 6, 7])
def test_solvers_find_bye_optimum_constrained_and_unconstrained(name, n):
    problem = _bye_problem(n, seed=80 + n)
    cons = Constraints(
        seeds=problem.athletes[:3],
        groups={problem.athletes[2]: "c1", problem.athletes[4]: "c1"},
    )
    for c in (None, cons):
        best = summarize(exhaustive_search(problem, c))["best_score"]
        res = SOLVERS[name](problem, 1_500, seed=0, constraints=c)
        assert res.score == pytest.approx(best, abs=1e-12)
        if c is not None:
            assert is_feasible(res.bracket, c)


@pytest.mark.parametrize("name", NAMES)
def test_bye_n12_constrained_constructive_sampling_and_budget(name):
    problem = _bye_problem(12, seed=92)
    a = problem.athletes
    cons = Constraints(
        seeds=a[:4],
        groups={a[0]: "g1", a[4]: "g1", a[5]: "g1", a[6]: "g2", a[7]: "g2"},
    )
    res = SOLVERS[name](problem, 150, seed=2, constraints=cons)
    assert res.evaluations == 150
    assert res.bracket == canonical(res.bracket)
    assert is_feasible(res.bracket, cons)
    assert res.score == pytest.approx(problem.score(res.bracket), abs=1e-12)
