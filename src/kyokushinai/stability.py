"""How stable is the optimal bracket of the real 8 athletes? Resampling diagnostics.

The exact optimum over the 315 distinct brackets (:mod:`kyokushinai.exhaustive`) is computed from
survey means of 28 pairs. Those means carry sampling noise from the respondents, the strength
score carries noise from the attribute raters, and the win model has an unknown slope ``k``. This
module measures how much each of these moves the optimum. It is descriptive: none of it is a
significance test, and no p-value or confidence statement about "the best bracket" is implied.

What is resampled and what is held fixed
    * The 8 athletes, the 315 brackets and the ASSUMED logistic win model (plan K-7) are fixed.
    * Respondent bootstrap: ``respondent_id`` clusters are drawn with replacement (all responses
      of one person travel together); strength and ``k = 2`` fixed; equal round weights.
    * Split half: respondents are split at random into two halves of equal size; the bracket is
      chosen on half A and scored on half B (selection bias / out-of-sample check).
    * Jackknife: each respondent deleted once (deterministic).
    * Fine ``k`` grid :data:`K_GRID` (fixed before any run; a sensitivity scan beyond the K-7
      values): survey means fixed.
    * Rater bootstrap: attribute raters E01-E10 drawn with replacement, strength recomputed with
      :func:`kyokushinai.features.athlete_table`; survey means fixed, ``k = 2``.

Scoring
    For a fixed win matrix the objective is linear in the pair enjoyment values, so every
    bracket's score is ``C @ e`` with ``C[b, p]`` = the score of bracket ``b`` under a unit
    enjoyment on pair ``p`` alone. ``C`` is built by calling :meth:`Problem.score` (the single
    objective) on those unit problems; no other score formula exists here, and tests check
    ``C @ e == Problem.score`` for every bracket.

Ranks use the same tie tolerance as :mod:`kyokushinai.exhaustive` (1e-12); "optimal" means rank 1.

Randomness: one labelled chain ``SeedSequence([STABILITY_STREAM, seed])`` spawning one child
stream each for the respondent bootstrap, the split halves and the rater bootstrap.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

from kyokushinai.data import (
    first_response_only,
    load_attributes,
    load_ratings,
    load_results,
    pair_id,
)
from kyokushinai.exhaustive import format_bracket
from kyokushinai.features import athlete_table
from kyokushinai.objective import Problem, enumerate_brackets, make_problem, survey_enjoyment
from kyokushinai.winprob import K_MAIN, win_matrix

STABILITY_STREAM = 7_007
K_GRID: tuple[float, ...] = (
    0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 5.0,
)
TIE_TOL = 1e-12
_Q = (0.025, 0.5, 0.9, 0.975)


@dataclass(frozen=True, eq=False)
class Linear:
    """Bracket scores as a linear map of pair enjoyment for one fixed win matrix."""

    brackets: tuple[tuple[str, ...], ...]
    pair_ids: tuple[str, ...]
    coef: np.ndarray  # (n_brackets, n_pairs)

    def scores(self, pair_values: np.ndarray) -> np.ndarray:
        """``pair_values``: (n_pairs,) or (B, n_pairs) in ``pair_ids`` order -> bracket scores."""
        return np.asarray(pair_values) @ self.coef.T


def linear_scores(problem: Problem) -> Linear:
    """Build ``C`` with ``C[b, p] = Problem(unit enjoyment on pair p).score(bracket b)``."""
    athletes = problem.athletes
    brackets = tuple(enumerate_brackets(athletes))
    pairs = [(a, b) for a, b in combinations(athletes, 2)]
    coef = np.empty((len(brackets), len(pairs)))
    index = {a: i for i, a in enumerate(athletes)}
    for p, (a, b) in enumerate(pairs):
        unit = np.zeros((len(athletes), len(athletes)))
        unit[index[a], index[b]] = unit[index[b], index[a]] = 1.0
        single = Problem(athletes, unit, problem.win, problem.round_weights)
        coef[:, p] = [single.score(br) for br in brackets]
    return Linear(brackets, tuple(pair_id(a, b) for a, b in pairs), coef)


def cluster_sums(
    ratings: pd.DataFrame, pair_ids: Sequence[str]
) -> tuple[tuple[str, ...], np.ndarray, np.ndarray]:
    """Per respondent: rating sums per pair ``S`` (n_resp, n_pairs) and response counts ``R``.

    Pair means of any weighting ``w`` of respondents are ``(w @ S) / (w @ R)``.
    """
    sums = ratings.pivot_table(
        index="respondent_id", columns="pair_id", values="rating", aggfunc="sum"
    )
    counts = ratings.groupby(["respondent_id", "pair_id"]).size().unstack("pair_id")
    missing = sorted(set(pair_ids) - set(sums.columns))
    if missing:
        raise ValueError(f"ratings lack pairs {missing}")
    sums, counts = sums[list(pair_ids)], counts[list(pair_ids)]
    if counts.isna().any().any() or (counts.nunique(axis=1) != 1).any():
        raise ValueError("every response must rate every pair exactly once")
    return tuple(sums.index), sums.to_numpy(float), counts.iloc[:, 0].to_numpy(float)


def pair_means(weights: np.ndarray, sums: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Weighted pair means; ``weights`` (n_resp,) or (B, n_resp) respondent multiplicities."""
    w = np.atleast_2d(weights).astype(float)
    return (w @ sums) / (w @ counts)[:, None]


def ranks(scores: np.ndarray, j: np.ndarray | int) -> np.ndarray:
    """Rank (1 = best, ties within 1e-12 share) of bracket ``j`` in each row of ``scores``."""
    scores = np.atleast_2d(scores)
    j = np.broadcast_to(np.asarray(j), (scores.shape[0],))
    own = scores[np.arange(scores.shape[0]), j]
    return 1 + (scores > own[:, None] + TIE_TOL).sum(axis=1)


def _quant(x: np.ndarray) -> dict:
    q = np.quantile(x, _Q)
    return {"mean": float(np.mean(x)), "sd": float(np.std(x, ddof=1)) if len(x) > 1 else 0.0,
            "q025": float(q[0]), "median": float(q[1]), "q90": float(q[2]),
            "q975": float(q[3]), "max": float(np.max(x)), "min": float(np.min(x))}


def respondent_bootstrap(
    linear: Linear, sums: np.ndarray, counts: np.ndarray, n_boot: int, rng
) -> dict:
    """Cluster bootstrap over respondents. All statistics refer to full-data bracket order."""
    n_resp = sums.shape[0]
    full = linear.scores(pair_means(np.ones(n_resp), sums, counts)[0])
    order = np.argsort(-full, kind="stable")
    main, second = int(order[0]), int(order[1])
    full_rank = ranks(np.tile(full, (len(full), 1)), np.arange(len(full)))

    weights = rng.multinomial(n_resp, np.full(n_resp, 1.0 / n_resp), size=n_boot)
    scores = linear.scores(pair_means(weights, sums, counts))
    best_idx = scores.argmax(axis=1)
    best = scores.max(axis=1)
    mean = scores.mean(axis=1)
    main_rank = ranks(scores, main)
    freq = pd.Series(best_idx).value_counts()
    top = [
        {"bracket": linear.brackets[i], "full_rank": int(full_rank[i]),
         "share": float(c / n_boot)}
        for i, c in freq.head(5).items()
    ]
    gap12 = scores[:, main] - scores[:, second]
    return {
        "n_boot": n_boot,
        "n_respondents": n_resp,
        "main_bracket": linear.brackets[main],
        "full_best_minus_mean": float(full[main] - full.mean()),
        "full_gap_1_2": float(full[main] - full[second]),
        "share_main_optimal": float(np.mean(main_rank == 1)),
        "n_distinct_optima": int(freq.size),
        "top_optima": top,
        "main_rank": _quant(main_rank.astype(float)),
        "share_main_top5": float(np.mean(main_rank <= 5)),
        "share_main_top10": float(np.mean(main_rank <= 10)),
        "regret": _quant(best - scores[:, main]),
        "main_minus_mean": _quant(scores[:, main] - mean),
        "reselected_best_minus_mean": _quant(best - mean),
        "gap_1_2": _quant(gap12),
        "share_gap_1_2_flipped": float(np.mean(gap12 < -TIE_TOL)),
    }


def split_half(
    linear: Linear, sums: np.ndarray, counts: np.ndarray, n_splits: int, rng
) -> dict:
    """Choose the bracket on a random half of respondents, score it on the other half.

    The halves are disjoint and of equal size ``n_resp // 2``; with an odd number of
    respondents one respondent is left out of each split.
    """
    n_resp = sums.shape[0]
    half = n_resp // 2
    wa = np.zeros((n_splits, n_resp))
    wb = np.zeros((n_splits, n_resp))
    for s in range(n_splits):
        perm = rng.permutation(n_resp)
        wa[s, perm[:half]] = 1.0
        wb[s, perm[half : 2 * half]] = 1.0
    sa = linear.scores(pair_means(wa, sums, counts))
    sb = linear.scores(pair_means(wb, sums, counts))
    chosen = sa.argmax(axis=1)
    rows = np.arange(n_splits)
    in_sample = sa[rows, chosen] - sa.mean(axis=1)
    out_sample = sb[rows, chosen] - sb.mean(axis=1)
    return {
        "n_splits": n_splits,
        "half": half,
        "in_sample": _quant(in_sample),
        "out_of_sample": _quant(out_sample),
        "share_out_of_sample_le_0": float(np.mean(out_sample <= 0)),
        "out_of_sample_rank": _quant(ranks(sb, chosen).astype(float)),
    }


def jackknife(linear: Linear, sums: np.ndarray, counts: np.ndarray) -> dict:
    """Delete one respondent at a time (deterministic)."""
    n_resp = sums.shape[0]
    full = linear.scores(pair_means(np.ones(n_resp), sums, counts)[0])
    main = int(np.argmax(full))
    weights = 1.0 - np.eye(n_resp)
    main_rank = ranks(linear.scores(pair_means(weights, sums, counts)), main)
    return {
        "n_deleted": n_resp,
        "n_main_optimal": int((main_rank == 1).sum()),
        "worst_rank": int(main_rank.max()),
    }


def k_scan(
    enjoyment: pd.DataFrame, strength: pd.Series, ks: Sequence[float] = K_GRID
) -> pd.DataFrame:
    """Optimum per k (survey means fixed); the k=K_MAIN optimum is tracked across the grid."""
    per_k = {}
    brackets = None
    for k in ks:
        problem = make_problem(enjoyment, win_matrix(strength, k))
        if brackets is None:
            brackets = tuple(enumerate_brackets(problem.athletes))
        per_k[k] = np.array([problem.score(b) for b in brackets])
    if K_MAIN not in per_k:
        problem = make_problem(enjoyment, win_matrix(strength, K_MAIN))
        per_k[K_MAIN] = np.array([problem.score(b) for b in brackets])
    main = int(np.argmax(per_k[K_MAIN]))
    rows, previous = [], None
    for k in ks:
        s = per_k[k]
        best = int(np.argmax(s))
        rows.append(
            {"k": k, "best_bracket": brackets[best],
             "changed": previous is not None and best != previous,
             "main_rank": int(ranks(s, main)[0]), "regret": float(s[best] - s[main]),
             "mean": float(s.mean()), "main_minus_mean": float(s[main] - s.mean()),
             "best_minus_mean": float(s[best] - s.mean())}
        )
        previous = best
    return pd.DataFrame(rows)


def rater_bootstrap(
    enjoyment: pd.DataFrame,
    attributes: pd.DataFrame,
    results: pd.DataFrame,
    n_boot: int,
    rng,
    k: float = K_MAIN,
) -> dict:
    """Resample attribute raters (survey means fixed); strength via ``athlete_table``."""
    def scores_for(attr: pd.DataFrame) -> np.ndarray:
        strength = athlete_table(attr, results)["overall"]
        problem = make_problem(enjoyment, win_matrix(strength, k))
        return np.array([problem.score(b) for b in brackets])

    brackets = tuple(enumerate_brackets(tuple(enjoyment.index)))
    full = scores_for(attributes)
    main = int(np.argmax(full))
    raters = np.array(sorted(attributes["rater_id"].unique()))
    rows_of = {r: np.flatnonzero(attributes["rater_id"].to_numpy() == r) for r in raters}
    main_rank = np.empty(n_boot)
    best_idx = np.empty(n_boot, dtype=int)
    for i in range(n_boot):
        drawn = rng.choice(raters, size=len(raters), replace=True)
        idx = np.concatenate([rows_of[r] for r in drawn])
        s = scores_for(attributes.iloc[idx])
        main_rank[i] = ranks(s, main)[0]
        best_idx[i] = int(np.argmax(s))
    return {
        "n_boot": n_boot,
        "n_raters": len(raters),
        "share_main_optimal": float(np.mean(main_rank == 1)),
        "n_distinct_optima": int(np.unique(best_idx).size),
        "main_rank": _quant(main_rank),
    }


def run(
    seed: int = 0,
    n_boot: int = 2000,
    n_splits: int = 2000,
    n_rater_boot: int = 2000,
    first_only: bool = False,
    ratings: pd.DataFrame | None = None,
    attributes: pd.DataFrame | None = None,
    results: pd.DataFrame | None = None,
) -> dict:
    """All diagnostics for the real data (or the given tables) with one seeded chain."""
    if ratings is None:
        ratings = load_ratings()
    if first_only:
        ratings = first_response_only(ratings)
    attributes = load_attributes() if attributes is None else attributes
    results = load_results() if results is None else results
    root = np.random.SeedSequence([STABILITY_STREAM, int(seed)])
    rng_boot, rng_split, rng_rater = (np.random.default_rng(s) for s in root.spawn(3))

    enjoyment = survey_enjoyment(ratings)
    strength = athlete_table(attributes, results)["overall"]
    problem = make_problem(enjoyment, win_matrix(strength, K_MAIN))
    linear = linear_scores(problem)
    _, sums, counts = cluster_sums(ratings, linear.pair_ids)
    return {
        "seed": seed,
        "first_only": first_only,
        "n_responses": int(counts.sum()),
        "bootstrap": respondent_bootstrap(linear, sums, counts, n_boot, rng_boot),
        "split": split_half(linear, sums, counts, n_splits, rng_split),
        "jackknife": jackknife(linear, sums, counts),
        "k_scan": k_scan(enjoyment, strength),
        "rater": rater_bootstrap(enjoyment, attributes, results, n_rater_boot, rng_rater)
        if n_rater_boot > 0 else None,
    }


# --------------------------------------------------------------------------- CLI


def _line(name: str, q: dict, fmt: str = ".4f") -> str:
    return (f"  {name:<38} mean {q['mean']:{fmt}}  sd {q['sd']:{fmt}}  2.5% {q['q025']:{fmt}}  "
            f"median {q['median']:{fmt}}  90% {q['q90']:{fmt}}  97.5% {q['q975']:{fmt}}  "
            f"max {q['max']:{fmt}}")


def report(out: dict) -> str:
    b, s, j, r = out["bootstrap"], out["split"], out["jackknife"], out["rater"]
    lines = [
        "Stability of the optimal bracket, real data N=8 (pseudonymised athletes A1-A8)",
        "Data: survey-mean pair enjoyment (plan K-6)"
        + (", first response per respondent only (K-5 sensitivity)" if out["first_only"]
           else ", all responses")
        + f"; {b['n_respondents']} respondents, {out['n_responses']} responses",
        "Fixed: the 8 athletes, the 315 brackets, the ASSUMED win model p = logistic(k * "
        "strength difference)",
        f"  (k={K_MAIN:g}, equal round weights unless stated). Descriptive resampling only: "
        "not a significance test.",
        f"Seed {out['seed']}: one labelled chain SeedSequence([{STABILITY_STREAM}, seed]).",
        "Ranks: 1 = best among 315, ties within 1e-12 share a rank.",
        "",
        f"== 1. Respondent cluster bootstrap ({b['n_boot']} replicates; respondents resampled "
        "with all their responses; strength fixed) ==",
        f"  full-data optimum: {format_bracket(b['main_bracket'])}",
        f"  full-data best - random mean {b['full_best_minus_mean']:.4f}; "
        f"best - second {b['full_gap_1_2']:.4f}",
        f"  share of replicates where the full-data optimum is optimal: "
        f"{b['share_main_optimal']:.4f}",
        f"  distinct brackets optimal in >= 1 replicate: {b['n_distinct_optima']}",
        "  most frequent replicate optima (full-data rank, share):",
    ]
    for t in b["top_optima"]:
        lines.append(f"    rank {t['full_rank']:>3}  share {t['share']:.4f}  "
                     f"{format_bracket(t['bracket'])}")
    lines += [
        _line("rank of full-data optimum", b["main_rank"], ".1f"),
        f"  share full-data optimum in top 5: {b['share_main_top5']:.4f}; in top 10: "
        f"{b['share_main_top10']:.4f}",
        _line("regret (replicate best - its score)", b["regret"]),
        _line("full-data optimum - random mean", b["main_minus_mean"]),
        _line("reselected best - random mean", b["reselected_best_minus_mean"]),
        _line("score(1st) - score(2nd), full order", b["gap_1_2"]),
        f"  share of replicates where 2nd beats 1st: {b['share_gap_1_2_flipped']:.4f}",
        "",
        f"== 2. Split half ({s['n_splits']} random splits, {s['half']} + {s['half']} "
        "respondents; choose on A, score on B) ==",
        _line("in-sample chosen - random mean (A)", s["in_sample"]),
        _line("out-of-sample chosen - mean (B)", s["out_of_sample"]),
        f"  share out-of-sample difference <= 0: {s['share_out_of_sample_le_0']:.4f}",
        _line("out-of-sample rank of chosen", s["out_of_sample_rank"], ".1f"),
        "",
        f"== 3. Delete-one-respondent jackknife ({j['n_deleted']} deletions) ==",
        f"  full-data optimum stays optimal in {j['n_main_optimal']}/{j['n_deleted']}; "
        f"worst rank {j['worst_rank']}",
        "",
        "== 4. Fine k grid (fixed list, survey means fixed; scores across k are NOT "
        "comparable) ==",
        f"  main = optimum at k={K_MAIN:g}; * = optimum differs from the previous k",
        f"  {'k':>5} {'mean':>9} {'best-mean':>9} {'main-mean':>9} {'main_rank':>9} "
        f"{'regret':>8}   optimum",
    ]
    for row in out["k_scan"].itertuples(index=False):
        mark = "*" if row.changed else " "
        lines.append(
            f"{mark} {row.k:>5g} {row.mean:9.4f} {row.best_minus_mean:9.4f} "
            f"{row.main_minus_mean:9.4f} {row.main_rank:>9} {row.regret:8.4f}   "
            f"{format_bracket(row.best_bracket)}"
        )
    lines.append("")
    if r is not None:
        lines += [
            f"== 5. Attribute-rater bootstrap ({r['n_boot']} replicates over {r['n_raters']} "
            "raters; survey means fixed; strength recomputed) ==",
            f"  share where the full-data optimum stays optimal: {r['share_main_optimal']:.4f}",
            f"  distinct optima: {r['n_distinct_optima']}",
            _line("rank of full-data optimum", r["main_rank"], ".1f"),
            "",
        ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--boot", type=int, default=2000)
    parser.add_argument("--splits", type=int, default=2000)
    parser.add_argument("--rater-boot", type=int, default=2000, dest="rater_boot")
    parser.add_argument("--first-response-only", action="store_true", dest="first_only")
    args = parser.parse_args(argv)
    out = run(args.seed, args.boot, args.splits, args.rater_boot, args.first_only)
    print(report(out))


if __name__ == "__main__":
    main()
