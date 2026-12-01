"""Tests for kyokushinai.dqn and kyokushinai.rl_benchmark (masked DQN & MaskablePPO)."""

from __future__ import annotations

import numpy as np
import pytest

from kyokushinai import rl_benchmark
from kyokushinai.dqn import RLSearchResult, masked_dqn
from kyokushinai.exhaustive import exhaustive_search, summarize
from kyokushinai.objective import Problem, canonical
from kyokushinai.rl_benchmark import maskable_ppo


def _synthetic_problem(n: int, seed: int = 0) -> Problem:
    rng = np.random.default_rng(seed)
    ids = tuple(f"S{i:02d}" for i in range(1, n + 1))
    e = rng.uniform(1.0, 5.0, (n, n))
    e = (e + e.T) / 2.0
    p = rng.uniform(0.1, 0.9, (n, n))
    win = np.triu(p, 1) + np.triu(1.0 - p, 1).T
    n_rounds = (n - 1).bit_length()
    return Problem(ids, e, win, (1.0,) * n_rounds)


@pytest.mark.parametrize("solver_fn", [masked_dqn, maskable_ppo])
@pytest.mark.parametrize("budget", [1, 10, 35])
@pytest.mark.parametrize("n", [6, 8])
def test_rl_solvers_respect_exact_budget_and_canonical_contract(solver_fn, budget, n):
    problem = _synthetic_problem(n, seed=40 + n)
    calls: list[int] = []
    original = problem.score_indices

    class Spy:
        def __getattr__(self, attr):
            return getattr(problem, attr)

        def score_indices(self, order):
            calls.append(1)
            return original(order)

    res = solver_fn(Spy(), budget, seed=1)
    assert isinstance(res, RLSearchResult)
    assert res.evaluations == budget == len(calls)
    assert res.bracket == canonical(res.bracket)
    assert res.greedy_bracket == canonical(res.greedy_bracket)
    assert res.score == pytest.approx(problem.score(res.bracket), abs=1e-12)
    assert res.greedy_score == pytest.approx(problem.score(res.greedy_bracket), abs=1e-12)
    assert res.wall_seconds > 0.0


@pytest.mark.parametrize("solver_fn", [masked_dqn, maskable_ppo])
def test_rl_solvers_seed_determinism_and_n4_optimum(solver_fn):
    p8 = _synthetic_problem(8, seed=5)
    a = solver_fn(p8, 30, seed=2)
    b = solver_fn(p8, 30, seed=2)
    assert a.bracket == b.bracket
    assert a.score == pytest.approx(b.score, abs=1e-12)
    assert a.greedy_bracket == b.greedy_bracket
    assert a.greedy_score == pytest.approx(b.greedy_score, abs=1e-12)
    assert a.history == b.history

    p4 = _synthetic_problem(4, seed=6)
    best = summarize(exhaustive_search(p4))["best_score"]
    res = solver_fn(p4, 40, seed=0)
    assert res.score == pytest.approx(best, abs=1e-12)


def test_rl_benchmark_cli_smoke(monkeypatch, capsys):
    p4 = _synthetic_problem(4, seed=11)
    monkeypatch.setattr(rl_benchmark, "real_problem", lambda: p4)
    monkeypatch.setattr(rl_benchmark, "PART_A_BUDGETS", (15,))
    monkeypatch.setattr(rl_benchmark, "PART_A_SEEDS", (0,))
    monkeypatch.setattr(rl_benchmark, "PART_B_NS", (16,))
    monkeypatch.setattr(rl_benchmark, "PART_B_RHOS", (0.7,))
    monkeypatch.setattr(rl_benchmark, "PART_B_BUDGET", 20)
    monkeypatch.setattr(rl_benchmark, "PART_B_SEEDS", (0,))
    monkeypatch.setattr(rl_benchmark, "BASELINE_SAMPLES", 20)
    orig_part_c = rl_benchmark.run_part_c
    monkeypatch.setattr(
        rl_benchmark,
        "run_part_c",
        lambda part_b_runs=None: orig_part_c(
            part_b_runs=part_b_runs, n=16, rho=0.7, budget_rl=20, seeds=(0,)
        ),
    )

    rc = rl_benchmark.main(["--part", "all"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "ASSUMPTION" in out
    assert "SYNTHETIC DATA" in out
    assert "masked_dqn" in out
    assert "maskable_ppo" in out
