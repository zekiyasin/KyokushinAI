"""Exhaustive search over all distinct single-elimination brackets (N <= 8, byes supported).

Every distinct bracket is scored with the single objective (:meth:`Problem.score`, AGENTS.md
section 6); nothing here computes its own score. For N=8 there are 8!/2**7 = 315 brackets (for
N=6 with 2 byes there are 135; for N=5 with 3 byes there are 30), so the exact optimum and the
full score distribution are available.

Random-bracket baseline
    "A random bracket" has two possible definitions: uniform over the *distinct* brackets, or
    uniform over valid slot placements of the athletes and indistinguishable byes (no bye-vs-bye).
    Each distinct bracket corresponds to the same number of valid slot assignments
    (``2**(M-1) * B!`` for ``M = bracket_size(N)`` and ``B = M - N``), all with the same score,
    so both definitions give the same distribution and the same mean. ``summarize()["mean"]`` is
    therefore the expected score of a random bracket (the baseline).

The win probability inside the objective is an assumption (see :mod:`kyokushinai.winprob`);
results are reported for every k in ``K_VALUES``. The search is deterministic: no seed is needed.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import numpy as np
import pandas as pd

from kyokushinai.data import first_response_only, load_ratings
from kyokushinai.objective import (
    Constraints,
    Problem,
    doubling_weights,
    enumerate_brackets,
    is_feasible,
    real_problem,
)
from kyokushinai.winprob import K_MAIN, K_VALUES

MAX_N = 8
_ROUND = 12  # scores are compared after rounding to this many decimals (float noise)


def exhaustive_search(problem: Problem, constraints: Constraints | None = None) -> pd.DataFrame:
    """Score every distinct (and, if given, feasible) bracket.

    Columns: ``rank`` (1 = best; equal scores within 1e-12 share a rank), ``bracket`` (tuple),
    ``score``, ``round_1`` .. ``round_m`` (weighted per-round contributions, summing to
    ``score``). Sorted by score descending, ties by bracket. ``ValueError`` if N > 8.
    """
    if problem.n > MAX_N:
        raise ValueError(f"exhaustive search supports N <= {MAX_N}, got N={problem.n}")
    rows = []
    for bracket in enumerate_brackets(problem.athletes):
        if constraints is not None and not is_feasible(bracket, constraints):
            continue
        parts = problem.breakdown(bracket)
        rows.append((bracket, float(sum(parts)), parts))
    rows.sort(key=lambda r: (-round(r[1], _ROUND), r[0]))
    rank_cols = [f"round_{r + 1}" for r in range(problem.n_rounds)]
    table = pd.DataFrame(
        {
            "bracket": [r[0] for r in rows],
            "score": [r[1] for r in rows],
            **{c: [r[2][i] for r in rows] for i, c in enumerate(rank_cols)},
        }
    )
    ranks: list[int] = []
    top = None
    for pos, score in enumerate(table["score"]):
        if top is None or abs(score - top) > 1e-12:
            top, current = score, pos + 1
        ranks.append(current)
    table.insert(0, "rank", ranks)
    return table


def summarize(table: pd.DataFrame, atol: float = 1e-12) -> dict:
    """Distribution summary. ``mean`` is the random-bracket baseline; ``std`` uses ddof=0 (the
    table is the whole population of brackets)."""
    if table.empty:
        raise ValueError("cannot summarize an empty table (no feasible bracket)")
    scores = table["score"].to_numpy(dtype=float)
    best = float(scores.max())
    optimal = table[np.abs(scores - best) <= atol].sort_values("bracket")
    mean = float(scores.mean())
    return {
        "n_brackets": len(table),
        "best_score": best,
        "n_optimal": len(optimal),
        "best_bracket": optimal["bracket"].iloc[0],
        "best_brackets": list(optimal["bracket"]),
        "mean": mean,
        "std": float(scores.std(ddof=0)),
        "min": float(scores.min()),
        "median": float(np.median(scores)),
        "max": best,
        "gap_best_minus_mean": best - mean,
        "gap_best_minus_min": best - float(scores.min()),
    }


def sensitivity(ratings: pd.DataFrame | None = None) -> pd.DataFrame:
    """K_VALUES x {equal, doubling} grid on the real problem.

    Each row: summary fields of that cell, the cell's optimal bracket, and the main setting's
    (k=K_MAIN, equal weights) optimal bracket evaluated in this cell: ``main_best_score``,
    ``main_best_rank`` and ``regret`` = cell optimum - that score.
    """
    if ratings is None:
        ratings = load_ratings()
    n = len(real_problem(K_MAIN, ratings=ratings).athletes)
    schemes = {"equal": None, "doubling": doubling_weights(n)}
    main_table = exhaustive_search(real_problem(K_MAIN, None, ratings))
    main_best = summarize(main_table)["best_bracket"]
    rows = []
    for weights_name, weights in schemes.items():
        for k in K_VALUES:
            problem = real_problem(k, weights, ratings)
            table = exhaustive_search(problem)
            summary = summarize(table)
            main_score = problem.score(main_best)
            rank = int(table.loc[table["bracket"] == main_best, "rank"].iloc[0])
            row = {"k": k, "weights": weights_name}
            row.update({key: val for key, val in summary.items() if key != "best_brackets"})
            row.update(
                main_best_score=main_score,
                main_best_rank=rank,
                regret=max(0.0, summary["best_score"] - main_score),
            )
            rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- CLI


def format_bracket(bracket: Sequence[str]) -> str:
    """Readable nested form, e.g. ``((A1 A5) (A2 A7)) ((A3 A4) (A6 A8))`` for N=8."""

    def rec(seq: Sequence[str]) -> str:
        if len(seq) == 1:
            return seq[0]
        half = len(seq) // 2
        return f"({rec(seq[:half])} {rec(seq[half:])})"

    half = len(bracket) // 2
    if len(bracket) <= 2:
        return rec(bracket)
    return f"{rec(bracket[:half])} {rec(bracket[half:])}"


def _print_table(title: str, table: pd.DataFrame, n_rounds: int) -> None:
    print(title)
    cols = " ".join(f"{'round_' + str(r + 1):>9}" for r in range(n_rounds))
    print(f"{'rank':>4}  {'bracket':<44} {'score':>10} {cols}")
    for row in table.itertuples(index=False):
        parts = " ".join(f"{getattr(row, f'round_{r + 1}'):9.4f}" for r in range(n_rounds))
        print(f"{row.rank:>4}  {format_bracket(row.bracket):<44} {row.score:10.4f} {parts}")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--first-response-only", action="store_true", dest="first_only")
    parser.add_argument("--top", type=int, default=10)
    args = parser.parse_args(argv)

    ratings = load_ratings()
    if args.first_only:
        ratings = first_response_only(ratings)
    problem = real_problem(K_MAIN, None, ratings)
    table = exhaustive_search(problem)
    s = summarize(table)

    print("Exhaustive search, all distinct brackets (deterministic: no randomness, no seed)")
    print("Data: survey-mean pair enjoyment (plan K-6)"
          + (", first response per respondent only (K-5 sensitivity)" if args.first_only else
             ", all responses"))
    print(f"Brackets: {s['n_brackets']} distinct, unconstrained (N={problem.n})")
    print("Win probability: ASSUMPTION p = logistic(k * overall difference); k not estimable,")
    print(f"  main setting k={K_MAIN:g}, reported for k in {tuple(K_VALUES)}")
    print("Score: round-weighted expected total enjoyment of the matches played")
    print("Baseline: mean = expected score of a random bracket (uniform over distinct brackets)")
    print()
    print(f"== Main setting: k={K_MAIN:g}, equal round weights ==")
    for key in ("n_brackets", "best_score", "n_optimal", "mean", "std", "min", "median", "max",
                "gap_best_minus_mean", "gap_best_minus_min"):
        val = s[key]
        print(f"{key:<22} {val if isinstance(val, int) else f'{val:.6f}'}")
    print()
    _print_table(f"Top {args.top} brackets", table.head(args.top), problem.n_rounds)
    print()
    _print_table("Worst bracket", table.tail(1), problem.n_rounds)
    print()
    print("== Sensitivity: k x round weights (doubling = 1, 2, 4) ==")
    sens = sensitivity(ratings)
    print(f"{'k':>4} {'weights':<9} {'best':>9} {'mean':>9} {'std':>8} {'min':>9} {'gap_mean':>9} "
          f"{'n_opt':>5} {'main_rank':>9} {'regret':>9}  best_bracket")
    for r in sens.itertuples(index=False):
        print(f"{r.k:>4g} {r.weights:<9} {r.best_score:9.4f} {r.mean:9.4f} {r.std:8.4f} "
              f"{r.min:9.4f} {r.gap_best_minus_mean:9.4f} {r.n_optimal:>5} "
              f"{r.main_best_rank:>9} {r.regret:9.4f}  {format_bracket(r.best_bracket)}")


if __name__ == "__main__":
    main()
