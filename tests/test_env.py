"""Tests for kyokushinai.env (BracketEnv with action masking and bye support)."""

from __future__ import annotations

import numpy as np
import pytest

from kyokushinai.env import BracketEnv, rollout_random
from kyokushinai.localsearch import BudgetedObjective, BudgetExhausted
from kyokushinai.objective import Problem, canonical, enumerate_brackets, n_distinct


def _synthetic_problem(n: int, seed: int = 0) -> Problem:
    rng = np.random.default_rng(seed)
    ids = tuple(f"S{i:02d}" for i in range(1, n + 1))
    e = rng.uniform(1.0, 5.0, (n, n))
    e = (e + e.T) / 2.0
    p = rng.uniform(0.1, 0.9, (n, n))
    win = np.triu(p, 1) + np.triu(1.0 - p, 1).T
    n_rounds = (n - 1).bit_length()
    return Problem(ids, e, win, (1.0,) * n_rounds)


@pytest.mark.parametrize("n", [4, 5, 6, 8, 16])
@pytest.mark.parametrize("fix_first_slot", [True, False])
def test_random_masked_policy_never_produces_invalid_action(n, fix_first_slot):
    problem = _synthetic_problem(n, seed=10 + n)
    env = BracketEnv(problem, fix_first_slot=fix_first_slot)
    rng = np.random.default_rng(100 + n)
    n_episodes = 200 if n <= 8 else 40
    for _ in range(n_episodes):
        obs, info = env.reset()
        assert obs.shape == env.observation_space.shape
        assert ((obs >= 0.0) & (obs <= 1.0)).all()
        terminated = False
        steps = 0
        while not terminated:
            mask = info["action_mask"]
            assert mask.dtype == bool and mask.shape == (env.action_space.n,)
            assert mask.any()
            action = int(rng.choice(np.flatnonzero(mask)))
            obs, reward, terminated, truncated, info = env.step(action)
            assert not truncated
            steps += 1
            if not terminated:
                assert reward == 0.0
            else:
                bracket = info["bracket"]
                assert bracket == canonical(bracket)
                assert reward == pytest.approx(problem.score(bracket), abs=1e-12)
        expected_steps = (problem.n_slots - 1) if fix_first_slot else problem.n_slots
        assert steps == expected_steps


def test_invalid_action_and_step_after_done_raise():
    problem = _synthetic_problem(5, seed=1)
    env = BracketEnv(problem, fix_first_slot=True)
    _, info = env.reset()
    # Slot 0 has athlete 0 fixed; athlete 0 is masked out at slot 1.
    assert not info["action_mask"][0]
    with pytest.raises(ValueError, match="invalid action"):
        env.step(0)
    with pytest.raises(ValueError, match="invalid action"):
        env.step(-1)
    with pytest.raises(ValueError, match="invalid action"):
        env.step(99)

    rng = np.random.default_rng(2)
    rollout_random(env, rng)
    with pytest.raises(RuntimeError, match="terminated"):
        env.step(1)


@pytest.mark.parametrize("n", [4, 5])
def test_fix_first_slot_reaches_all_canonical_brackets(n):
    problem = _synthetic_problem(n, seed=20 + n)
    env = BracketEnv(problem, fix_first_slot=True)
    rng = np.random.default_rng(30 + n)
    seen = set()
    for _ in range(600):
        bracket, _ = rollout_random(env, rng)
        seen.add(bracket)
    assert seen == set(enumerate_brackets(problem.athletes))
    assert len(seen) == n_distinct(n)


def test_budgeted_objective_integration():
    problem = _synthetic_problem(6, seed=7)
    obj = BudgetedObjective(problem, 3)
    env = BracketEnv(problem, objective=obj, fix_first_slot=True)
    rng = np.random.default_rng(8)
    for k in range(1, 4):
        rollout_random(env, rng)
        assert obj.evaluations == k
    with pytest.raises(BudgetExhausted):
        rollout_random(env, rng)
    assert obj.evaluations == 3
