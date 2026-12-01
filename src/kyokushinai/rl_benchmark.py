"""sb3-contrib MaskablePPO wrapper and unified Phase 3 RL benchmark (plan items f3-02b, f3-03).

Compares all five solvers under identical evaluation budgets and equal wall-clock time:
``random_search``, ``hill_climb``, ``simulated_annealing``, ``masked_dqn``, and ``maskable_ppo``.

Fixed pre-registered MaskablePPO hyperparameters (set before any f3-03 run):
    * Policy: ``MlpPolicy`` with ``net_arch=[128, 128]`` (matching ``masked_dqn``), ``gamma=1.0``,
      ``gae_lambda=0.95``, ``learning_rate=3e-4``, ``n_epochs=4``, ``device="cpu"``.
    * Rollout buffer: ``n_ep_rollout = min(25, budget - 1)``, ``n_steps = n_ep_rollout * ep_len``,
      and ``batch_size = d * ep_len`` for the largest divisor ``d`` of ``n_ep_rollout`` in
      ``(25, 10, 5, 4, 3, 2, 1)`` so ``n_steps % batch_size == 0`` without truncation.
    * Reward normalisation: a thin internal wrapper standardises terminal scores using running
      Welford statistics so PPO's critic receives ``O(1)`` targets across ``N = 8, 16, 32``, while
      ``BudgetedObjective`` inside ``BracketEnv`` always records the true unscaled objective.
    * Budget accounting: ``model.learn`` runs ``((budget - 1) // n_ep_rollout) * n_ep_rollout``
      training episodes, followed by 1 deterministic greedy rollout (``greedy_score``) and any
      remainder episodes (``deterministic=False``) so total evaluations equal ``budget`` exactly.

CLI: ``uv run python -m kyokushinai.rl_benchmark [--part A|B|C|all]``
"""

from __future__ import annotations

import argparse
import math
import random
import time
from collections.abc import Sequence
from typing import Any

import gymnasium
import numpy as np
import pandas as pd
import torch
from sb3_contrib import MaskablePPO

from kyokushinai.dqn import RLSearchResult, masked_dqn
from kyokushinai.env import BracketEnv
from kyokushinai.exhaustive import exhaustive_search, summarize
from kyokushinai.localsearch import (
    BudgetedObjective,
    _hill_body,
    _random_body,
    _Space,
    _swapped,
    hill_climb,
    random_baseline,
    random_search,
    simulated_annealing,
    solver_rng,
    swap_neighbours,
)
from kyokushinai.objective import Problem, canonical, real_problem
from kyokushinai.synthetic import SYNTHETIC_WARNING, SyntheticSpec, generate
from kyokushinai.winprob import K_MAIN

PPO_STREAM = 6_007
PPO_LR = 3e-4
PPO_EPOCHS = 4
PPO_GAE_LAMBDA = 0.95
PPO_NET_ARCH = [128, 128]
PPO_MAX_EP_ROLLOUT = 25

PART_A_BUDGETS: tuple[int, ...] = (150, 500)
PART_A_SEEDS: tuple[int, ...] = tuple(range(10))
PART_B_NS: tuple[int, ...] = (16, 32)
PART_B_RHOS: tuple[float, ...] = (0.7, 0.0)
PART_B_BUDGET: int = 2_000
PART_B_SEEDS: tuple[int, ...] = tuple(range(5))
BASELINE_SAMPLES: int = 2_000
BASELINE_SEED: int = 20_261_201

ALL_SOLVERS: tuple[str, ...] = (
    "random_search",
    "hill_climb",
    "simulated_annealing",
    "masked_dqn",
    "maskable_ppo",
)
RL_SOLVERS: frozenset[str] = frozenset({"masked_dqn", "maskable_ppo"})


class _ScaledRewardEnv(gymnasium.Wrapper[np.ndarray, int, np.ndarray, int]):
    """Normalises terminal rewards for PPO's critic without touching BudgetedObjective."""

    def __init__(self, env: BracketEnv) -> None:
        super().__init__(env)
        self._count = 0
        self._mean = 0.0
        self._m2 = 0.0

    def action_masks(self) -> np.ndarray:
        return self.env.action_masks()

    def step(
        self, action: int | np.integer
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(int(action))
        if not terminated:
            return obs, 0.0, terminated, truncated, info
        self._count += 1
        delta = reward - self._mean
        self._mean += delta / self._count
        self._m2 += delta * (reward - self._mean)
        if self._count == 1:
            return obs, 0.0, terminated, truncated, info
        std = max(math.sqrt(self._m2 / self._count), 1e-3)
        return obs, float((reward - self._mean) / std), terminated, truncated, info


def _rollout_ppo(
    env: BracketEnv, model: MaskablePPO, *, deterministic: bool
) -> tuple[tuple[str, ...], float]:
    obs, info = env.reset()
    terminated = False
    reward = 0.0
    while not terminated:
        action, _ = model.predict(
            obs, action_masks=info["action_mask"], deterministic=deterministic
        )
        obs, reward, terminated, _, info = env.step(int(action))
    return info["bracket"], float(reward)


def maskable_ppo(
    problem: Problem,
    budget: int,
    seed: int,
    *,
    fix_first_slot: bool = True,
) -> RLSearchResult:
    """Train ``sb3_contrib.MaskablePPO`` for ``budget`` evaluations on ``problem``."""
    if isinstance(budget, bool) or not isinstance(budget, int | np.integer) or int(budget) < 1:
        raise ValueError(f"budget must be an int >= 1, got {budget!r}")
    if isinstance(seed, bool) or not isinstance(seed, int | np.integer) or int(seed) < 0:
        raise ValueError(f"seed must be an int >= 0, got {seed!r}")
    budget = int(budget)
    seed = int(seed)

    t0 = time.perf_counter()
    torch.set_num_threads(1)
    ss = np.random.SeedSequence([PPO_STREAM, seed])
    c_py, c_sb3 = ss.spawn(2)
    sb3_seed = int(c_sb3.generate_state(1)[0])
    random.seed(int(c_py.generate_state(1)[0]))
    torch.manual_seed(sb3_seed)

    objective = BudgetedObjective(problem, budget)
    base_env = BracketEnv(problem, objective=objective, fix_first_slot=fix_first_slot)
    wrapped_env = _ScaledRewardEnv(base_env)
    ep_len = (problem.n_slots - 1) if fix_first_slot else problem.n_slots

    if budget == 1:
        model = MaskablePPO(
            "MlpPolicy",
            wrapped_env,
            n_steps=ep_len,
            batch_size=ep_len,
            n_epochs=PPO_EPOCHS,
            learning_rate=PPO_LR,
            gamma=1.0,
            gae_lambda=PPO_GAE_LAMBDA,
            policy_kwargs={"net_arch": PPO_NET_ARCH},
            seed=sb3_seed,
            device="cpu",
            verbose=0,
        )
        greedy_bracket, _ = _rollout_ppo(base_env, model, deterministic=True)
    else:
        n_ep_rollout = min(PPO_MAX_EP_ROLLOUT, budget - 1)
        train_rollouts = (budget - 1) // n_ep_rollout
        n_steps = n_ep_rollout * ep_len
        div = next(d for d in (25, 10, 5, 4, 3, 2, 1) if n_ep_rollout % d == 0)
        batch_size = div * ep_len

        model = MaskablePPO(
            "MlpPolicy",
            wrapped_env,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=PPO_EPOCHS,
            learning_rate=PPO_LR,
            gamma=1.0,
            gae_lambda=PPO_GAE_LAMBDA,
            policy_kwargs={"net_arch": PPO_NET_ARCH},
            seed=sb3_seed,
            device="cpu",
            verbose=0,
        )
        model.learn(total_timesteps=train_rollouts * n_steps)
        greedy_bracket, _ = _rollout_ppo(base_env, model, deterministic=True)
        while objective.remaining > 0:
            _rollout_ppo(base_env, model, deterministic=False)

    wall = time.perf_counter() - t0
    if objective.evaluations != budget or objective.best_order is None:  # pragma: no cover
        raise RuntimeError(f"expected {budget} evaluations, got {objective.evaluations}")
    best_bracket = canonical(problem.bracket_from_indices(objective.best_order))
    best_score = problem.score(best_bracket)
    greedy_score = problem.score(greedy_bracket)
    return RLSearchResult(
        bracket=best_bracket,
        score=best_score,
        greedy_bracket=greedy_bracket,
        greedy_score=greedy_score,
        evaluations=objective.evaluations,
        wall_seconds=wall,
        history=tuple(objective.history),
        solver="maskable_ppo",
        seed=seed,
        budget=budget,
    )


# --------------------------------------------------------------------------- time-boxed heuristics


class _TimedStop(Exception):
    pass


class _TimedObjective:
    """Wall-clock-capped wrapper around :meth:`Problem.score_indices`."""

    def __init__(self, problem: Problem, deadline: float) -> None:
        self.problem = problem
        self.deadline = deadline
        self.evaluations = 0
        self.best_score = -math.inf
        self.best_order: np.ndarray | None = None

    def evaluate(self, order: np.ndarray) -> float:
        if self.evaluations > 0 and time.perf_counter() >= self.deadline:
            raise _TimedStop
        self.evaluations += 1
        score = self.problem.score_indices(order)
        if score > self.best_score:
            self.best_score = score
            self.best_order = np.array(order, copy=True)
        return score


def _timed_heuristic(
    name: str, problem: Problem, wall_budget_s: float, seed: int
) -> tuple[float, int, float]:
    t0 = time.perf_counter()
    deadline = t0 + max(wall_budget_s, 1e-4)
    obj = _TimedObjective(problem, deadline)
    space = _Space(problem, None, solver_rng(seed))
    try:
        if name == "random_search":
            _random_body(obj, space)  # type: ignore[arg-type]
        elif name == "hill_climb":
            _hill_body(obj, space)  # type: ignore[arg-type]
        elif name == "simulated_annealing":
            _timed_sa_body(obj, space, deadline)
        else:  # pragma: no cover
            raise ValueError(name)
    except _TimedStop:
        pass
    wall = time.perf_counter() - t0
    if obj.best_order is None:  # pragma: no cover
        raise RuntimeError("no evaluation completed")
    score = problem.score(canonical(problem.bracket_from_indices(obj.best_order)))
    return score, obj.evaluations, wall


def _timed_sa_body(obj: _TimedObjective, space: _Space, deadline: float) -> None:
    t_start = time.perf_counter()
    current = space.random_bracket()
    current_score = obj.evaluate(current)
    deltas = []
    for _ in range(50):
        cand = space.random_neighbour(current)
        if cand is None:
            break
        deltas.append(abs(obj.evaluate(cand) - current_score))
    probe_elapsed = max(time.perf_counter() - t_start, 1e-6)
    rate = obj.evaluations / probe_elapsed
    est_steps = max(1, int(rate * max(deadline - time.perf_counter(), 1e-4)))
    mean_delta = float(np.mean(deltas)) if deltas else 0.0
    t0 = mean_delta / -math.log(0.5) if mean_delta > 0 else 1e-12
    t = 0
    pairs = swap_neighbours(space.m)
    while True:
        temperature = t0 * (1e-3) ** min(1.0, t / est_steps)
        i, j = pairs[int(space.rng.integers(len(pairs)))]
        cand = _swapped(current, int(i), int(j))
        score = obj.evaluate(cand)
        t += 1
        delta = score - current_score
        if delta >= 0 or space.rng.random() < math.exp(delta / temperature):
            current, current_score = cand, score


# --------------------------------------------------------------------------- unified benchmark


def _run_one_solver(name: str, problem: Problem, budget: int, seed: int) -> dict[str, Any]:
    if name == "random_search":
        t0 = time.perf_counter()
        res = random_search(problem, budget, seed)
        return {
            "bracket": res.bracket, "score": res.score,
            "greedy_bracket": None, "greedy_score": float("nan"),
            "wall_seconds": time.perf_counter() - t0,
        }
    if name == "hill_climb":
        t0 = time.perf_counter()
        res = hill_climb(problem, budget, seed)
        return {
            "bracket": res.bracket, "score": res.score,
            "greedy_bracket": None, "greedy_score": float("nan"),
            "wall_seconds": time.perf_counter() - t0,
        }
    if name == "simulated_annealing":
        t0 = time.perf_counter()
        res = simulated_annealing(problem, budget, seed)
        return {
            "bracket": res.bracket, "score": res.score,
            "greedy_bracket": None, "greedy_score": float("nan"),
            "wall_seconds": time.perf_counter() - t0,
        }
    if name == "masked_dqn":
        res = masked_dqn(problem, budget, seed)
        return {
            "bracket": res.bracket, "score": res.score,
            "greedy_bracket": res.greedy_bracket, "greedy_score": res.greedy_score,
            "wall_seconds": res.wall_seconds,
        }
    if name == "maskable_ppo":
        res = maskable_ppo(problem, budget, seed)
        return {
            "bracket": res.bracket, "score": res.score,
            "greedy_bracket": res.greedy_bracket, "greedy_score": res.greedy_score,
            "wall_seconds": res.wall_seconds,
        }
    raise ValueError(f"unknown solver {name!r}")


def run_part_a(
    problem: Problem | None = None,
    budgets: Sequence[int] | None = None,
    seeds: Sequence[int] | None = None,
) -> tuple[dict, pd.DataFrame]:
    """Real ``N = 8`` comparison against the exhaustive optimum."""
    budgets = PART_A_BUDGETS if budgets is None else budgets
    seeds = PART_A_SEEDS if seeds is None else seeds
    prob = real_problem() if problem is None else problem
    table = exhaustive_search(prob)
    summary = summarize(table)
    rank_of = dict(zip(table["bracket"], table["rank"], strict=True))
    rows = []
    for budget in budgets:
        for seed in seeds:
            for solver in ALL_SOLVERS:
                out = _run_one_solver(solver, prob, budget, seed)
                rank = int(rank_of[out["bracket"]])
                g_br = out["greedy_bracket"]
                g_rank = int(rank_of[g_br]) if g_br is not None else np.nan
                rows.append(
                    {
                        "solver": solver,
                        "budget": budget,
                        "seed": seed,
                        "score": out["score"],
                        "gap": max(0.0, summary["best_score"] - out["score"]),
                        "optimal": rank == 1,
                        "rank": rank,
                        "greedy_score": out["greedy_score"],
                        "greedy_gap": (
                            max(0.0, summary["best_score"] - out["greedy_score"])
                            if g_br is not None else float("nan")
                        ),
                        "greedy_optimal": (g_rank == 1) if g_br is not None else False,
                        "wall_seconds": out["wall_seconds"],
                    }
                )
    return summary, pd.DataFrame(rows)


def run_part_b(
    ns: Sequence[int] | None = None,
    rhos: Sequence[float] | None = None,
    budget: int | None = None,
    seeds: Sequence[int] | None = None,
    baseline_samples: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """SYNTHETIC ``N = 16, 32`` × ``rho = 0.7, 0.0`` equal-evaluation benchmark."""
    ns = PART_B_NS if ns is None else ns
    rhos = PART_B_RHOS if rhos is None else rhos
    budget = PART_B_BUDGET if budget is None else budget
    seeds = PART_B_SEEDS if seeds is None else seeds
    baseline_samples = BASELINE_SAMPLES if baseline_samples is None else baseline_samples
    base_rows, rows = [], []
    for n in ns:
        for rho in rhos:
            for s in seeds:
                instance = generate(SyntheticSpec(n=n, seed=s, rho=rho))
                problem = instance.problem(k=K_MAIN)
                base = random_baseline(
                    problem, baseline_samples, (BASELINE_SEED, n, int(round(rho * 100)), s)
                )
                rb_mean, rb_std = float(base.mean()), float(base.std(ddof=1))
                base_rows.append(
                    {
                        "n": n, "rho": rho, "instance": s, "label": instance.label,
                        "rb_mean": rb_mean, "rb_std": rb_std,
                    }
                )
                for solver in ALL_SOLVERS:
                    out = _run_one_solver(solver, problem, budget, s)
                    rows.append(
                        {
                            "n": n, "rho": rho, "instance": s, "seed": s,
                            "budget": budget, "solver": solver,
                            "score": out["score"],
                            "gain": out["score"] - rb_mean,
                            "gain_per_match": (out["score"] - rb_mean) / (n - 1),
                            "z": (out["score"] - rb_mean) / rb_std,
                            "greedy_score": out["greedy_score"],
                            "greedy_gain": (
                                out["greedy_score"] - rb_mean
                                if not np.isnan(out["greedy_score"]) else float("nan")
                            ),
                            "wall_seconds": out["wall_seconds"],
                        }
                    )
    return pd.DataFrame(base_rows), pd.DataFrame(rows)


def summarize_part_b(runs: pd.DataFrame) -> pd.DataFrame:
    """Summary per ``(n, rho, solver)`` plus paired difference against ``hill_climb``."""
    ref = runs[runs["solver"] == "hill_climb"].set_index(["n", "rho", "instance"])
    out = []
    for (n, rho, solver), grp in runs.groupby(["n", "rho", "solver"], sort=False):
        row: dict[str, Any] = {
            "n": n, "rho": rho, "solver": solver, "runs": len(grp),
            "mean_score": grp["score"].mean(),
            "mean_gain": grp["gain"].mean(),
            "mean_gain_per_match": grp["gain_per_match"].mean(),
            "mean_z": grp["z"].mean(),
            "greedy_gain": grp["greedy_gain"].mean(),
            "mean_wall_s": grp["wall_seconds"].mean(),
        }
        if solver != "hill_climb":
            other = ref.loc[[(n, rho, i) for i in grp["instance"]], "score"]
            diff = grp["score"].to_numpy() - other.to_numpy()
            row.update(
                diff_vs_hc=float(diff.mean()),
                diff_sd=float(diff.std(ddof=1)) if len(diff) > 1 else float("nan"),
                better=int((diff > 1e-9).sum()),
                ties=int((np.abs(diff) <= 1e-9).sum()),
                worse=int((diff < -1e-9).sum()),
            )
        out.append(row)
    return pd.DataFrame(out)


def run_part_c(
    part_b_runs: pd.DataFrame | None = None,
    n: int = 32,
    rho: float = 0.7,
    budget_rl: int | None = None,
    seeds: Sequence[int] | None = None,
) -> pd.DataFrame:
    """SYNTHETIC equal wall-clock time comparison at ``N = 32, rho = 0.7``."""
    budget_rl = PART_B_BUDGET if budget_rl is None else budget_rl
    seeds = PART_B_SEEDS if seeds is None else seeds
    rows = []
    for s in seeds:
        instance = generate(SyntheticSpec(n=n, seed=s, rho=rho))
        problem = instance.problem(k=K_MAIN)

        if part_b_runs is not None:
            sub = part_b_runs[
                (part_b_runs["n"] == n)
                & (part_b_runs["rho"] == rho)
                & (part_b_runs["instance"] == s)
            ]
            dqn_row = sub[sub["solver"] == "masked_dqn"].iloc[0]
            ppo_row = sub[sub["solver"] == "maskable_ppo"].iloc[0]
            dqn_score, dqn_wall = float(dqn_row["score"]), float(dqn_row["wall_seconds"])
            ppo_score, ppo_wall = float(ppo_row["score"]), float(ppo_row["wall_seconds"])
        else:
            dqn_res = masked_dqn(problem, budget_rl, s)
            ppo_res = maskable_ppo(problem, budget_rl, s)
            dqn_score, dqn_wall = dqn_res.score, dqn_res.wall_seconds
            ppo_score, ppo_wall = ppo_res.score, ppo_res.wall_seconds

        rows.append(
            {"instance": s, "solver": "masked_dqn", "score": dqn_score,
             "evaluations": budget_rl, "wall_seconds": dqn_wall}
        )
        rows.append(
            {"instance": s, "solver": "maskable_ppo", "score": ppo_score,
             "evaluations": budget_rl, "wall_seconds": ppo_wall}
        )
        for h in ("random_search", "hill_climb", "simulated_annealing"):
            sc, evals, wall = _timed_heuristic(h, problem, dqn_wall, s)
            rows.append(
                {"instance": s, "solver": h, "score": sc,
                 "evaluations": evals, "wall_seconds": wall}
            )
    return pd.DataFrame(rows)


def _print_part_a(summary: dict, runs: pd.DataFrame) -> None:
    print("== Part A: Real N=8 (A1-A8), k=2 (ASSUMED win model), equal round weights ==")
    print(f"Exact optimum (315 brackets): {summary['best_score']:.6f}; "
          f"random mean: {summary['mean']:.6f}")
    print(f"{'budget':>6} {'solver':<20} {'opt':>5} {'mean_gap':>9} {'mean_rank':>9} "
          f"{'g_opt':>5} {'g_gap':>9} {'wall_s':>7}")
    for (budget, solver), g in runs.groupby(["budget", "solver"], sort=False):
        n = len(g)
        g_opt = f"{int(g['greedy_optimal'].sum()):>2}/{n}" if solver in RL_SOLVERS else "  n/a"
        g_gap = f"{g['greedy_gap'].mean():9.6f}" if solver in RL_SOLVERS else f"{'n/a':>9}"
        print(f"{budget:>6} {solver:<20} {int(g['optimal'].sum()):>2}/{n} "
              f"{g['gap'].mean():9.6f} {g['rank'].mean():9.2f} {g_opt:>5} {g_gap} "
              f"{g['wall_seconds'].mean():7.2f}")
    print()


def _print_part_b(summ: pd.DataFrame) -> None:
    print(f"== Part B: {SYNTHETIC_WARNING} (equal evaluation budget = {PART_B_BUDGET}) ==")
    print("5 independent instances per (N, rho) cell; paired diff = solver - hill_climb")
    print(f"{'N':>3} {'rho':>4} {'solver':<20} {'score':>9} {'gain':>8} {'gain/m':>7} "
          f"{'z':>7} {'g_gain':>8} {'wall_s':>7} {'diff_hc':>9} {'sd':>7} {'b/t/w':>7}")
    for r in summ.itertuples(index=False):
        g_gain = f"{r.greedy_gain:8.4f}" if not pd.isna(r.greedy_gain) else f"{'n/a':>8}"
        if r.solver == "hill_climb":
            diff_str = f"{'-':>9} {'-':>7} {'-':>7}"
        else:
            diff_str = f"{r.diff_vs_hc:9.4f} {r.diff_sd:7.4f} {r.better}/{r.ties}/{r.worse}"
        print(f"{r.n:>3} {r.rho:>4.1f} {r.solver:<20} {r.mean_score:9.4f} {r.mean_gain:8.4f} "
              f"{r.mean_gain_per_match:7.4f} {r.mean_z:7.3f} {g_gain} "
              f"{r.mean_wall_s:7.2f} {diff_str}")
    print()


def _print_part_c(df: pd.DataFrame) -> None:
    print(f"== Part C: {SYNTHETIC_WARNING} (equal wall-clock = masked_dqn time, N=32, rho=0.7) ==")
    print(f"{'solver':<20} {'runs':>4} {'mean_score':>10} {'mean_evals':>11} {'mean_wall_s':>11}")
    for solver in ALL_SOLVERS:
        g = df[df["solver"] == solver]
        if g.empty:
            continue
        print(f"{solver:<20} {len(g):>4} {g['score'].mean():10.4f} "
              f"{g['evaluations'].mean():11.1f} {g['wall_seconds'].mean():11.2f}")
    print()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 3 RL vs heuristics benchmark.")
    parser.add_argument("--part", choices=("A", "B", "C", "all"), default="all")
    args = parser.parse_args(argv)

    print("Phase 3 RL benchmark: all solvers call the single objective (Problem.score_indices).")
    print("Win probability is an ASSUMPTION: p = logistic(k * strength diff), k=2 (plan K-7).")
    print()
    if args.part in ("A", "all"):
        summary, runs_a = run_part_a()
        _print_part_a(summary, runs_a)
    runs_b = None
    if args.part in ("B", "all"):
        _, runs_b = run_part_b()
        _print_part_b(summarize_part_b(runs_b))
    if args.part in ("C", "all"):
        df_c = run_part_c(part_b_runs=runs_b)
        _print_part_c(df_c)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
