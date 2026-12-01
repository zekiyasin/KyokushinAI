"""Budgeted heuristic bracket search: random search, hill climbing, simulated annealing.

Every solver scores brackets only through :class:`BudgetedObjective`, which calls the single
objective (:meth:`Problem.score_indices`, AGENTS.md section 6) and counts the calls. The budget is
the number of objective evaluations; the counter lives outside the solvers and a call beyond the
budget raises :class:`BudgetExhausted`, so no solver can exceed it. The wrapper also records the
best bracket and the (sparse) best-so-far history, so solvers cannot misreport either.

Brackets are integer slot orders internally (``order[slot] = athlete index``); results are
returned as canonical id tuples (:func:`kyokushinai.objective.canonical`).

Neighbourhood (hill climbing and annealing)
    Swap the athletes in two slots ``i < j`` that are not in the same first-round match
    (``i // 2 != j // 2``). A swap inside one first-round match is a subtree swap (same bracket)
    and is never generated. When the two matches are siblings (they meet in round 2,
    ``i // 4 == j // 4``), ``swap(i, j)`` and ``swap(i ^ 1, j ^ 1)`` give the same bracket (the
    two new matches only trade places under a subtree swap), so only the swaps whose left slot is
    the first slot of its match are kept. Every remaining swap gives a distinct bracket, different
    from the current one: ``N*(N-1)/2 - N`` neighbours (20 for N=8, 104 for N=16, 1952 for N=64).
    (Fixed bug: the first version kept both duplicates, 24 swaps / 20 brackets at N=8.)

Fixed hyper-parameters (set before any reported run, not tuned on reported instances)
    * hill climbing: first-improvement in a freshly shuffled neighbour order; strict improvement
      (``> current + 1e-12``); when no neighbour improves, restart from a uniform random bracket.
    * annealing: start from a uniform random bracket; spend ``max(5, ceil(0.02 * budget))``
      evaluations (capped at ``budget // 2``) on random neighbours of the start to measure the
      mean absolute score change ``d``; ``T0 = d / ln 2`` (an average worsening move is first
      accepted with probability 1/2); geometric cooling ``T = T0 * 1e-3 ** (t / (R - 1))`` over the
      ``R`` remaining evaluations; Metropolis acceptance; no restarts.
    * random search: ``budget`` independent uniform random brackets (with replacement).

Constraints (optional, plan K-9)
    Only feasible brackets are visited: starts are drawn uniformly from the feasible brackets
    (exactly by enumeration for N <= 8; by rejection sampling above that), infeasible neighbours
    are skipped and do not cost budget. If no feasible bracket exists (or none is found by
    rejection sampling) a ``ValueError`` explains why.

Randomness: every solver takes ``seed`` and uses only
``numpy.random.default_rng([SOLVER_STREAM, seed])``, a stream labelled apart from the synthetic
instance streams (which also start from small integers).

Budget definition: the number of objective calls. Re-evaluating a bracket (random search draws
with replacement; hill climbing re-scans neighbours after a restart) counts against the budget.

CLI: ``uv run python -m kyokushinai.localsearch [--part A|B|all] [--first-response-only]``
    A: real 8 athletes vs the exhaustive optimum; B: SYNTHETIC N=16/32/64 vs random baselines.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from kyokushinai.data import first_response_only, load_ratings
from kyokushinai.exhaustive import exhaustive_search, summarize
from kyokushinai.objective import (
    Constraints,
    Problem,
    canonical,
    enumerate_brackets,
    is_feasible,
    real_problem,
    violations,
)
from kyokushinai.synthetic import SYNTHETIC_WARNING, SyntheticSpec, generate
from kyokushinai.winprob import K_MAIN

IMPROVE_TOL = 1e-12
SA_PROBE_FRACTION = 0.02
SA_MIN_PROBES = 5
SA_ACCEPT_AT_START = 0.5
SA_END_RATIO = 1e-3
MAX_REJECTION_DRAWS = 200_000
_ENUMERATE_MAX_N = 8
_RANDOM_NEIGHBOUR_TRIES = 200
SOLVER_STREAM = 5_005  # label of the solver random stream: default_rng([SOLVER_STREAM, seed])


def solver_rng(seed: int) -> np.random.Generator:
    """The random stream of a solver run with ``seed`` (separate from instance streams)."""
    return np.random.default_rng([SOLVER_STREAM, int(seed)])


class BudgetExhausted(Exception):
    """Raised when a solver asks for an evaluation beyond its budget."""


class BudgetedObjective:
    """Counting wrapper around :meth:`Problem.score_indices`; the only way solvers score."""

    def __init__(self, problem: Problem, budget: int, track_distinct: bool = False) -> None:
        if isinstance(budget, bool) or not isinstance(budget, int) or budget < 1:
            raise ValueError(f"budget must be an int >= 1, got {budget!r}")
        self.problem = problem
        self.budget = budget
        self.evaluations = 0
        self.best_score = -math.inf
        self.best_order: np.ndarray | None = None
        self.history: list[tuple[int, float]] = []
        self.distinct: set[tuple[str, ...]] | None = set() if track_distinct else None

    @property
    def remaining(self) -> int:
        return self.budget - self.evaluations

    def evaluate(self, order: np.ndarray) -> float:
        if self.evaluations >= self.budget:
            raise BudgetExhausted
        self.evaluations += 1
        score = self.problem.score_indices(order)
        if self.distinct is not None:
            self.distinct.add(canonical(self.problem.bracket_from_indices(order)))
        if score > self.best_score:
            self.best_score = score
            self.best_order = np.array(order, copy=True)
            self.history.append((self.evaluations, score))
        return score


@dataclass(frozen=True)
class SearchResult:
    """``bracket`` is canonical; ``score == problem.score(bracket)``; ``history`` holds
    ``(evaluations, best score so far)`` at each improvement (strictly increasing)."""

    bracket: tuple[str, ...]
    score: float
    evaluations: int
    history: tuple[tuple[int, float], ...]
    solver: str
    seed: int
    budget: int
    distinct: int | None = None  # distinct brackets evaluated (only if tracking was requested)


def swap_neighbours(n: int) -> np.ndarray:
    """Slot pairs ``(i, j)``, ``i < j``, one per distinct neighbouring bracket; shape (K, 2).

    Excludes swaps inside a first-round match and, for sibling matches, the duplicate
    ``(i ^ 1, j ^ 1)`` of each kept ``(i, j)`` (kept: ``i`` even). ``K = N*(N-1)/2 - N``.
    """
    i, j = np.triu_indices(n, 1)
    different_match = (i // 2) != (j // 2)
    sibling_duplicate = ((i // 4) == (j // 4)) & (i % 2 == 1)
    keep = different_match & ~sibling_duplicate
    return np.stack((i[keep], j[keep]), axis=1)


def _swapped(order: np.ndarray, i: int, j: int) -> np.ndarray:
    out = order.copy()
    out[i], out[j] = out[j], out[i]
    return out


class _Space:
    """Bracket sampling and feasibility for one problem (constraints optional)."""

    def __init__(self, problem: Problem, constraints: Constraints | None, rng) -> None:
        self.problem = problem
        self.athletes = problem.athletes
        self.n = problem.n
        self.m = problem.n_slots
        self.rng = rng
        self.constraints = constraints
        self.pairs = swap_neighbours(self.m)
        self._feasible_pool: list[np.ndarray] | None = None
        if constraints is None:
            return
        probe = violations(next(enumerate_brackets(self.athletes)), constraints)
        hopeless = [v for v in probe if "no bracket can" in v]
        if hopeless:
            raise ValueError(f"no feasible bracket exists: {hopeless[0]}")
        if self.n <= _ENUMERATE_MAX_N:
            pool = [
                problem.indices(b)
                for b in enumerate_brackets(self.athletes)
                if is_feasible(b, constraints)
            ]
            if not pool:
                raise ValueError("no feasible bracket exists for these constraints")
            self._feasible_pool = pool

    def feasible(self, order: np.ndarray) -> bool:
        if self.constraints is None:
            return True
        return is_feasible(self.problem.bracket_from_indices(order), self.constraints)

    def _draw_bye_bracket(self) -> np.ndarray:
        """Sample a valid bye-containing bracket (satisfying seed constraints if any)."""
        m = self.m
        n = self.n
        b = self.problem.n_byes
        seeds_idx = [
            self.problem._index[s]
            for s in (self.constraints.seeds if self.constraints else ())
        ]
        seed_set = set(seeds_idx)
        unseeded = [i for i in range(n) if i not in seed_set]
        has_groups = bool(self.constraints and self.constraints.groups)
        max_tries = MAX_REJECTION_DRAWS if has_groups else 1

        for _ in range(max_tries):
            slots = np.full(m, -1, dtype=np.intp)
            bye_cursor = n
            if seeds_idx:
                pos0 = int(self.rng.integers(m))
                slots[pos0] = seeds_idx[0]
                if b > 0:
                    slots[pos0 ^ 1] = bye_cursor
                    bye_cursor += 1
                tier_start, k = 1, 1
                while tier_start < len(seeds_idx):
                    tier_end = min(len(seeds_idx), 1 << k)
                    tier_seeds = seeds_idx[tier_start:tier_end]
                    block_size = m >> k
                    empty_blocks = [
                        blk
                        for blk in range(1 << k)
                        if (slots[blk * block_size : (blk + 1) * block_size] == -1).all()
                    ]
                    chosen = self.rng.choice(empty_blocks, size=len(tier_seeds), replace=False)
                    for s_id, blk in zip(tier_seeds, chosen, strict=True):
                        offset = int(self.rng.integers(block_size))
                        pos = int(blk) * block_size + offset
                        slots[pos] = s_id
                        if bye_cursor < m:
                            slots[pos ^ 1] = bye_cursor
                            bye_cursor += 1
                    tier_start = tier_end
                    k += 1

            rem_byes = m - bye_cursor
            if rem_byes > 0:
                empty_matches = [
                    m_idx
                    for m_idx in range(m // 2)
                    if slots[2 * m_idx] == -1 and slots[2 * m_idx + 1] == -1
                ]
                chosen_m = self.rng.choice(empty_matches, size=rem_byes, replace=False)
                for m_idx in chosen_m:
                    side = int(self.rng.integers(2))
                    slots[2 * int(m_idx) + side] = bye_cursor
                    bye_cursor += 1

            if unseeded:
                slots[slots == -1] = self.rng.permutation(unseeded)
            if not has_groups or self.feasible(slots):
                return slots

        raise ValueError(
            f"no feasible bracket found in {MAX_REJECTION_DRAWS} uniform random draws "
            "(the constraints may be infeasible or very tight)"
        )

    def _bye_neighbours(self, order: np.ndarray) -> list[np.ndarray]:
        """Deduplicated valid feasible neighbours when ``n_byes > 0``."""
        n = self.n
        m = self.m
        cur_canon = canonical(self.problem.bracket_from_indices(order))
        seen = {cur_canon}
        out: list[np.ndarray] = []

        for i, j in self.pairs:
            if order[i] >= n and order[j] >= n:
                continue
            cand = _swapped(order, int(i), int(j))
            m1, m2 = int(i) // 2, int(j) // 2
            if (cand[2 * m1] >= n and cand[2 * m1 + 1] >= n) or (
                cand[2 * m2] >= n and cand[2 * m2 + 1] >= n
            ):
                continue
            if not self.feasible(cand):
                continue
            c = canonical(self.problem.bracket_from_indices(cand))
            if c not in seen:
                seen.add(c)
                out.append(cand)

        n_matches = m // 2
        for m1 in range(n_matches):
            for m2 in range(m1 + 1, n_matches):
                if m1 // 2 == m2 // 2:
                    continue
                cand = order.copy()
                cand[2 * m1 : 2 * m1 + 2] = order[2 * m2 : 2 * m2 + 2]
                cand[2 * m2 : 2 * m2 + 2] = order[2 * m1 : 2 * m1 + 2]
                if not self.feasible(cand):
                    continue
                c = canonical(self.problem.bracket_from_indices(cand))
                if c not in seen:
                    seen.add(c)
                    out.append(cand)

        return out

    def random_bracket(self) -> np.ndarray:
        if self.problem.n_byes == 0:
            if self.constraints is None:
                return self.rng.permutation(self.n)
            if self._feasible_pool is not None:
                return self._feasible_pool[int(self.rng.integers(len(self._feasible_pool)))].copy()
            for _ in range(MAX_REJECTION_DRAWS):
                order = self.rng.permutation(self.n)
                if self.feasible(order):
                    return order
            raise ValueError(
                f"no feasible bracket found in {MAX_REJECTION_DRAWS} uniform random draws "
                "(the constraints may be infeasible or very tight)"
            )
        if self._feasible_pool is not None:
            return self._feasible_pool[int(self.rng.integers(len(self._feasible_pool)))].copy()
        return self._draw_bye_bracket()

    def random_neighbour(self, order: np.ndarray) -> np.ndarray | None:
        """A uniform random feasible neighbour; None if no neighbour is feasible."""
        if self.problem.n_byes > 0:
            cands = self._bye_neighbours(order)
            if not cands:
                return None
            return cands[int(self.rng.integers(len(cands)))]
        for _ in range(_RANDOM_NEIGHBOUR_TRIES):
            i, j = self.pairs[int(self.rng.integers(len(self.pairs)))]
            cand = _swapped(order, i, j)
            if self.feasible(cand):
                return cand
        for idx in self.rng.permutation(len(self.pairs)):
            i, j = self.pairs[idx]
            cand = _swapped(order, i, j)
            if self.feasible(cand):
                return cand
        return None


def _run(
    name: str,
    body: Callable[[BudgetedObjective, _Space], None],
    problem: Problem,
    budget: int,
    seed: int,
    constraints: Constraints | None,
    track_distinct: bool = False,
) -> SearchResult:
    if isinstance(seed, bool) or not isinstance(seed, int | np.integer) or seed < 0:
        raise ValueError(f"seed must be an int >= 0, got {seed!r}")
    objective = BudgetedObjective(problem, budget, track_distinct)
    space = _Space(problem, constraints, solver_rng(int(seed)))
    try:
        body(objective, space)
    except BudgetExhausted:
        pass
    if objective.best_order is None:  # pragma: no cover - budget >= 1 always evaluates once
        raise RuntimeError("solver finished without evaluating any bracket")
    bracket = canonical(problem.bracket_from_indices(objective.best_order))
    # Reported score: the same objective on the canonical bracket (equal to the tracked best up
    # to float summation order; recomputed once so that score == problem.score(bracket)).
    score = problem.score(bracket)
    if abs(score - objective.best_score) > 1e-9 * max(1.0, abs(score)):
        raise RuntimeError("canonical bracket score differs from the tracked best")
    return SearchResult(
        bracket=bracket,
        score=score,
        evaluations=objective.evaluations,
        history=tuple(objective.history),
        solver=name,
        seed=int(seed),
        budget=budget,
        distinct=None if objective.distinct is None else len(objective.distinct),
    )


def _random_body(objective: BudgetedObjective, space: _Space) -> None:
    while True:
        objective.evaluate(space.random_bracket())


def _hill_body(objective: BudgetedObjective, space: _Space) -> None:
    while True:  # restarts
        current = space.random_bracket()
        current_score = objective.evaluate(current)
        improved = True
        while improved:
            improved = False
            if space.problem.n_byes > 0:
                cands = space._bye_neighbours(current)
                for idx in space.rng.permutation(len(cands)):
                    score = objective.evaluate(cands[int(idx)])
                    if score > current_score + IMPROVE_TOL:
                        current, current_score, improved = cands[int(idx)], score, True
                        break
            else:
                for idx in space.rng.permutation(len(space.pairs)):
                    i, j = space.pairs[idx]
                    cand = _swapped(current, i, j)
                    if not space.feasible(cand):
                        continue
                    score = objective.evaluate(cand)
                    if score > current_score + IMPROVE_TOL:
                        current, current_score, improved = cand, score, True
                        break


def _anneal_body(objective: BudgetedObjective, space: _Space) -> None:
    budget = objective.budget
    current = space.random_bracket()
    current_score = objective.evaluate(current)
    n_probe = min(max(SA_MIN_PROBES, math.ceil(SA_PROBE_FRACTION * budget)), budget // 2)
    deltas = []
    for _ in range(n_probe):
        cand = space.random_neighbour(current)
        if cand is None:
            break
        deltas.append(abs(objective.evaluate(cand) - current_score))
    mean_delta = float(np.mean(deltas)) if deltas else 0.0
    t0 = mean_delta / -math.log(SA_ACCEPT_AT_START) if mean_delta > 0 else 1e-12
    steps = max(1, objective.remaining - 1)
    t = 0
    while True:
        temperature = t0 * SA_END_RATIO ** min(1.0, t / steps)
        cand = space.random_neighbour(current)
        if cand is None:  # no feasible neighbour: jump to a new feasible bracket
            current = space.random_bracket()
            current_score = objective.evaluate(current)
            t += 1
            continue
        score = objective.evaluate(cand)
        t += 1
        delta = score - current_score
        if delta >= 0 or space.rng.random() < math.exp(delta / temperature):
            current, current_score = cand, score


def random_search(
    problem: Problem,
    budget: int,
    seed: int,
    constraints: Constraints | None = None,
    track_distinct: bool = False,
) -> SearchResult:
    """Best of ``budget`` uniform random (feasible) brackets: the equal-budget baseline."""
    return _run("random_search", _random_body, problem, budget, seed, constraints, track_distinct)


def hill_climb(
    problem: Problem,
    budget: int,
    seed: int,
    constraints: Constraints | None = None,
    track_distinct: bool = False,
) -> SearchResult:
    """First-improvement swap hill climbing with random restarts until the budget is spent."""
    return _run("hill_climb", _hill_body, problem, budget, seed, constraints, track_distinct)


def simulated_annealing(
    problem: Problem,
    budget: int,
    seed: int,
    constraints: Constraints | None = None,
    track_distinct: bool = False,
) -> SearchResult:
    """Swap-neighbourhood simulated annealing with the fixed schedule in the module docstring."""
    return _run(
        "simulated_annealing", _anneal_body, problem, budget, seed, constraints, track_distinct
    )


SOLVERS: dict[str, Callable[..., SearchResult]] = {
    "random_search": random_search,
    "hill_climb": hill_climb,
    "simulated_annealing": simulated_annealing,
}


# --------------------------------------------------------------------------- experiments

PART_A_BUDGETS = (50, 150)
PART_A_SEEDS = tuple(range(20))
PART_B_NS = (16, 32, 64)
PART_B_INSTANCES = tuple(range(5))
PART_B_SEEDS = tuple(range(5))
PART_B_BUDGETS = (2_000, 10_000)
BASELINE_SAMPLES = 2_000
BASELINE_SEED = 20_261_201  # separate stream for the single-random-bracket baseline


def run_part_a(
    problem: Problem,
    budgets: Sequence[int] = PART_A_BUDGETS,
    seeds: Sequence[int] = PART_A_SEEDS,
) -> tuple[dict, pd.DataFrame]:
    """Solvers vs the exhaustive optimum (N <= 8). Returns (exhaustive summary, per-run table)."""
    table = exhaustive_search(problem)
    summary = summarize(table)
    rank_of = dict(zip(table["bracket"], table["rank"], strict=True))
    rows = []
    for name, solver in SOLVERS.items():
        for budget in budgets:
            for seed in seeds:
                res = solver(problem, budget, seed, track_distinct=True)
                gap = summary["best_score"] - res.score
                rank = int(rank_of[res.bracket])
                rows.append(
                    {
                        "solver": name,
                        "budget": budget,
                        "seed": seed,
                        "score": res.score,
                        "gap": max(0.0, gap),
                        "optimal": rank == 1,
                        "rank": rank,
                        "distinct": res.distinct,
                    }
                )
    return summary, pd.DataFrame(rows)


def random_baseline(problem: Problem, samples: int, seed: Sequence[int] | int) -> np.ndarray:
    """Scores of ``samples`` uniform random brackets (outside any solver budget)."""
    rng = np.random.default_rng(seed)
    if problem.n_byes == 0:
        return np.array([problem.score_indices(rng.permutation(problem.n)) for _ in range(samples)])
    space = _Space(problem, None, rng)
    return np.array([problem.score_indices(space.random_bracket()) for _ in range(samples)])


def run_part_b(
    ns: Sequence[int] = PART_B_NS,
    instances: Sequence[int] = PART_B_INSTANCES,
    seeds: Sequence[int] = PART_B_SEEDS,
    budgets: Sequence[int] = PART_B_BUDGETS,
    baseline_samples: int = BASELINE_SAMPLES,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """SYNTHETIC runs. Returns (per-instance random-bracket baseline, per-run table)."""
    base_rows, rows = [], []
    for n in ns:
        for inst in instances:
            instance = generate(SyntheticSpec(n=n, seed=inst))
            problem = instance.problem(k=K_MAIN)
            base = random_baseline(problem, baseline_samples, (BASELINE_SEED, n, inst))
            rb_mean, rb_std = float(base.mean()), float(base.std(ddof=1))
            base_rows.append(
                {"n": n, "instance": inst, "label": instance.label, "rb_mean": rb_mean,
                 "rb_std": rb_std, "rb_max": float(base.max()), "samples": baseline_samples}
            )
            for budget in budgets:
                for seed in seeds:
                    for name, solver in SOLVERS.items():
                        res = solver(problem, budget, seed)
                        rows.append(
                            {"n": n, "instance": inst, "label": instance.label,
                             "budget": budget, "seed": seed, "solver": name,
                             "score": res.score, "evaluations": res.evaluations,
                             "gain": res.score - rb_mean,
                             "gain_per_match": (res.score - rb_mean) / (n - 1),
                             "z": (res.score - rb_mean) / rb_std}
                        )
    return pd.DataFrame(base_rows), pd.DataFrame(rows)


def summarize_part_b(runs: pd.DataFrame) -> pd.DataFrame:
    """Per (n, budget, solver): mean score/gain/z, spreads, paired difference vs random search."""
    out = []
    keys = ["n", "budget", "solver"]
    ref = runs[runs["solver"] == "random_search"].set_index(["n", "budget", "instance", "seed"])
    for (n, budget, solver), grp in runs.groupby(keys, sort=False):
        inst_means = grp.groupby("instance")["z"].mean()
        within_var = grp.groupby("instance")["z"].var(ddof=1)
        row = {
            "n": n, "budget": budget, "solver": solver, "runs": len(grp),
            "mean_score": grp["score"].mean(),
            "mean_gain": grp["gain"].mean(),
            "mean_gain_per_match": grp["gain_per_match"].mean(),
            "mean_z": grp["z"].mean(),
            "sd_z_between_instances": float(inst_means.std(ddof=1)) if len(inst_means) > 1
            else float("nan"),
            "sd_z_within_instance": float(np.sqrt(within_var.mean())) if len(grp) > len(
                inst_means) else float("nan"),
        }
        if solver != "random_search":
            other = ref.loc[[(n, budget, i, s) for i, s in zip(grp["instance"], grp["seed"],
                                                                  strict=True)], "score"]
            diff = grp["score"].to_numpy() - other.to_numpy()
            row.update(
                diff_mean=float(diff.mean()),
                diff_sd=float(diff.std(ddof=1)) if len(diff) > 1 else float("nan"),
                wins=int((diff > 1e-9).sum()),
                ties=int((np.abs(diff) <= 1e-9).sum()),
            )
        out.append(row)
    return pd.DataFrame(out)


def paired_difference(runs: pd.DataFrame, solver: str, reference: str) -> pd.DataFrame:
    """Per (n, budget): ``solver - reference`` score, paired by instance and seed index."""
    idx = ["n", "budget", "instance", "seed"]
    a = runs[runs["solver"] == solver].set_index(idx)["score"]
    b = runs[runs["solver"] == reference].set_index(idx)["score"]
    diff = (a - b.reindex(a.index)).rename("diff").reset_index()
    out = []
    for (n, budget), grp in diff.groupby(["n", "budget"], sort=False):
        d = grp["diff"].to_numpy()
        out.append(
            {"n": n, "budget": budget, "runs": len(d), "diff_mean": float(d.mean()),
             "diff_sd": float(d.std(ddof=1)) if len(d) > 1 else float("nan"),
             "better": int((d > 1e-9).sum()), "ties": int((np.abs(d) <= 1e-9).sum()),
             "worse": int((d < -1e-9).sum())}
        )
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- CLI


def _print_part_a(summary: dict, runs: pd.DataFrame, first_only: bool) -> None:
    print("== Part A: real data, N=8 (pseudonymised athletes A1-A8) ==")
    print("Data: survey-mean pair enjoyment (plan K-6)"
          + (", first response per respondent only (K-5 sensitivity)" if first_only
             else ", all responses"))
    print(f"Setting: k={K_MAIN:g} (ASSUMED win probability), equal round weights")
    print(f"Exact optimum from exhaustive search over {summary['n_brackets']} distinct brackets: "
          f"{summary['best_score']:.6f} ({summary['n_optimal']} optimal bracket(s)); "
          f"random-bracket mean {summary['mean']:.6f}")
    print(f"Budgets are below {summary['n_brackets']}: with a budget >= {summary['n_brackets']} "
          "exhaustive search is exact and these heuristics are unnecessary at N=8.")
    print("Budget = objective calls; re-evaluations count against the budget (random search "
          "draws with replacement, local searches re-evaluate).")
    print("rank = position of the returned bracket among all brackets (1 = optimum; ties share);")
    print("optimum = runs whose returned bracket has rank 1; distinct = mean number of different")
    print("brackets evaluated within the budget")
    print(f"{'solver':<20} {'budget':>6} {'optimum':>8} {'mean_gap':>9} {'worst_gap':>9} "
          f"{'mean_rank':>9} {'worst_rank':>10} {'distinct':>8}")
    for (solver, budget), g in runs.groupby(["solver", "budget"], sort=False):
        print(f"{solver:<20} {budget:>6} {int(g['optimal'].sum()):>3}/{len(g):<4} "
              f"{g['gap'].mean():9.6f} {g['gap'].max():9.6f} {g['rank'].mean():9.2f} "
              f"{g['rank'].max():>10} {g['distinct'].mean():8.1f}")
    print()


def _fmt(x: float, spec: str = "9.4f") -> str:
    return "nan".rjust(int(spec.split(".")[0])) if pd.isna(x) else format(x, spec)


def _print_part_b(base: pd.DataFrame, runs: pd.DataFrame) -> None:
    print(f"== Part B: {SYNTHETIC_WARNING} ==")
    print("Instances: default SyntheticSpec (assumed parameters, not fitted to the survey), "
          f"k={K_MAIN:g} (ASSUMED win probability), equal round weights")
    print("The exact optimum is UNKNOWN for these N; only baselines are available.")
    print(f"Baseline (i): one uniform random bracket = mean/std of {int(base['samples'].iloc[0])} "
          "random brackets per instance (separate seeded stream, outside any budget)")
    print("Baseline (ii): random_search with the same evaluation budget, paired by instance "
          "and seed index")
    print("n = runs; runs on the same instance are not independent; no SE/CI/p-values")
    print("Results hold for this fixed, untuned annealing schedule and the default generator "
          "parameters only.")
    print()
    print(f"{'label':<22} {'rb_mean':>9} {'rb_std':>8} {'rb_max':>9}")
    for r in base.itertuples(index=False):
        print(f"{r.label:<22} {r.rb_mean:9.4f} {r.rb_std:8.4f} {r.rb_max:9.4f}")
    print()
    summ = summarize_part_b(runs)
    print("gain = score - instance random-bracket mean; gain/m = gain / (N - 1 matches);")
    print("z = gain / instance random-bracket std;")
    print("sd_inst = sd of per-instance mean z; sd_seed = pooled within-instance sd of z;")
    print("diff = paired score difference vs random_search (mean, sd); wins/ties out of runs")
    print(f"{'N':>3} {'budget':>6} {'solver':<20} {'runs':>4} {'mean_score':>10} {'gain':>8} "
          f"{'gain/m':>7} {'z':>7} {'sd_inst':>7} {'sd_seed':>7} {'diff':>8} {'diff_sd':>8} "
          f"{'wins':>5} {'ties':>5}")
    for r in summ.itertuples(index=False):
        paired = (f"{_fmt(r.diff_mean, '8.4f')} {_fmt(r.diff_sd, '8.4f')} "
                  f"{int(r.wins):>5} {int(r.ties):>5}") if r.solver != "random_search" else (
            f"{'-':>8} {'-':>8} {'-':>5} {'-':>5}")
        print(f"{r.n:>3} {r.budget:>6} {r.solver:<20} {r.runs:>4} {r.mean_score:10.4f} "
              f"{r.mean_gain:8.4f} {r.mean_gain_per_match:7.4f} {r.mean_z:7.3f} "
              f"{_fmt(r.sd_z_between_instances, '7.3f')} "
              f"{_fmt(r.sd_z_within_instance, '7.3f')} {paired}")
    print()
    print("simulated_annealing - hill_climb, paired by instance and seed index "
          "(better = annealing higher)")
    print(f"{'N':>3} {'budget':>6} {'runs':>4} {'diff':>8} {'diff_sd':>8} {'better':>6} "
          f"{'ties':>5} {'worse':>5}")
    for r in paired_difference(runs, "simulated_annealing", "hill_climb").itertuples(index=False):
        print(f"{r.n:>3} {r.budget:>6} {r.runs:>4} {r.diff_mean:8.4f} {_fmt(r.diff_sd, '8.4f')} "
              f"{r.better:>6} {r.ties:>5} {r.worse:>5}")
    print()


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--part", choices=("A", "B", "all"), default="all")
    parser.add_argument("--first-response-only", action="store_true", dest="first_only",
                        help="part A only: first response per respondent (K-5)")
    args = parser.parse_args(argv)

    print("Budgeted bracket search. Budget = number of objective evaluations (Problem.score); "
          "the counter is outside the solvers.")
    print("Win probability is an ASSUMPTION: p = logistic(k * strength difference), no match "
          "data (plan K-7).")
    print(f"Solver seeds: part A {PART_A_SEEDS[0]}-{PART_A_SEEDS[-1]}, part B "
          f"{PART_B_SEEDS[0]}-{PART_B_SEEDS[-1]}; hyper-parameters fixed in the module docstring.")
    print()
    if args.part in ("A", "all"):
        ratings = load_ratings()
        if args.first_only:
            ratings = first_response_only(ratings)
        summary, runs = run_part_a(real_problem(K_MAIN, None, ratings))
        _print_part_a(summary, runs, args.first_only)
    if args.part in ("B", "all"):
        if args.first_only:
            print("(--first-response-only does not affect part B: synthetic data)")
        base, runs = run_part_b()
        _print_part_b(base, runs)


if __name__ == "__main__":
    main()
