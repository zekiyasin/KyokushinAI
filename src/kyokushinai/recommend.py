"""Bye-aware fixture scoring and bracket recommendation (plan items f2b-02, f2b-03).

Bridges the Phase 1 enjoyment models (:mod:`kyokushinai.models`) and the Phase 2 bracket
objective and solvers (:mod:`kyokushinai.objective`, :mod:`kyokushinai.exhaustive`,
:mod:`kyokushinai.localsearch`).

Hard honesty rules (AGENTS.md §5 #8, plan K-7, K-10, K-12)
    * **Proxy metric (K-10):** There is no spectator-count data in this project. Expected viewing
      enjoyment (1-5 survey scale) is treated as a proxy for spectator interest; this module never
      predicts spectator headcounts.
    * **Assumed win model (K-7):** Match win probabilities are an assumption
      ``p(a beats b) = logistic(k * (overall_a - overall_b))``; ``k = 2`` is the headline setting
      and sensitivity across ``K_VALUES = (0, 1, 2, 5)`` is always reported.
    * **Small-sample generalisation (K-12):** For new participants without survey ratings, pair
      enjoyment is predicted by ``ridge/all`` (when weight and prior results are supplied) or
      ``ridge/overall`` (when only the six attributes or ``overall`` are supplied), fitted on
      only 8 real athletes / 28 survey pairs. Known athletes ``A1``-``A8`` always use the real
      survey means directly (K-6).
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from kyokushinai.data import (
    ATHLETES,
    ATTRIBUTE_COLUMNS,
    first_response_only,
    load_attributes,
    load_ratings,
    load_results,
    pair_summary,
)
from kyokushinai.exhaustive import exhaustive_search, format_bracket, summarize
from kyokushinai.features import athlete_table, pair_features
from kyokushinai.localsearch import _Space, hill_climb
from kyokushinai.models import feature_columns, make_estimator
from kyokushinai.objective import (
    BYE,
    Constraints,
    Problem,
    _validate,
    canonical,
    doubling_weights,
    make_problem,
    survey_enjoyment,
    violations,
)
from kyokushinai.winprob import K_MAIN, K_VALUES, real_strength, win_matrix

PROXY_WARNING = (
    "PROXY METRIC: scores are expected spectator enjoyment (1-5 survey scale), treated as a "
    "proxy for spectator interest; NO spectator headcount is predicted or measured (plan K-10)."
)
WIN_WARNING = (
    "ASSUMED WIN MODEL: p(a beats b) = logistic(k * (overall_a - overall_b)); no match-outcome "
    "data exist (main k=2; see k sensitivity, plan K-7)."
)
MODEL_NOTES: dict[str, str] = {
    "ridge/all": (
        "SMALL-SAMPLE MODEL: pair enjoyment predicted by ridge/all fitted on 8 real athletes / "
        "28 survey pairs (leave-one-athlete-out MAE 0.200531 +/- 0.091446, n=8 folds; "
        "docs/deney-gunlugu.md D-3, plan K-12)."
    ),
    "ridge/overall": (
        "SMALL-SAMPLE MODEL: pair enjoyment predicted by ridge/overall fitted on 8 real athletes / "
        "28 survey pairs (leave-one-athlete-out MAE 0.208894 +/- 0.068835, n=8 folds; "
        "docs/deney-gunlugu.md D-3, plan K-12)."
    ),
}

EXTRA_COLUMNS: tuple[str, ...] = ("weight_kg", "best_rank", "mean_rank", "n_results")
_EXHAUSTIVE_MAX_N = 8
_BASELINE_STREAM = 20_261_202


# --------------------------------------------------------------------------- data structures


@dataclass(frozen=True, eq=False)
class PreparedProblem:
    """Validated bracket problem and metadata needed for ``k`` sensitivity checks."""

    problem: Problem
    strength: pd.Series
    enjoyment: pd.DataFrame
    source: Literal["survey_mean", "ridge/all", "ridge/overall"]
    n_clipped_pairs: int
    warnings: tuple[str, ...]
    athlete_features: pd.DataFrame | None = None

    def rebuild_for_k(
        self, k: float, round_weights: Sequence[float] | None = None
    ) -> Problem:
        """Rebuild the objective for another ``k`` without refitting the enjoyment model."""
        weights = self.problem.round_weights if round_weights is None else round_weights
        return make_problem(self.enjoyment, win_matrix(self.strength, k), weights)


@dataclass(frozen=True)
class ScoreReport:
    """Evaluation of a caller-supplied bracket (preserving its bye placement)."""

    bracket: tuple[str, ...]
    canonical_bracket: tuple[str, ...]
    n_athletes: int
    n_byes: int
    n_matches: int
    k: float
    round_weights: tuple[float, ...]
    score: float
    score_per_match: float
    breakdown: tuple[float, ...]
    source: str
    n_clipped_pairs: int
    violations: tuple[str, ...]
    baseline_basis: Literal["exact", "mc_estimate"]
    n_brackets_or_samples: int
    random_mean: float
    random_std: float
    gain_vs_random: float
    gain_per_match: float
    rank: int | None
    percentile_above_or_equal: float
    k_sensitivity: pd.DataFrame
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class RecommendReport:
    """Recommended fixture for a set of participants plus baseline and ``k`` sensitivity."""

    bracket: tuple[str, ...]
    n_athletes: int
    n_byes: int
    n_matches: int
    k: float
    round_weights: tuple[float, ...]
    score: float
    score_per_match: float
    breakdown: tuple[float, ...]
    source: str
    n_clipped_pairs: int
    solver: Literal["exhaustive", "hill_climb"]
    exact: bool
    evaluations: int
    constraints_applied: bool
    baseline_basis: Literal["exact", "mc_estimate"]
    n_brackets_or_samples: int
    random_mean: float
    random_std: float
    gain_vs_random: float
    gain_per_match: float
    percentile_above_or_equal: float
    k_sensitivity: pd.DataFrame
    warnings: tuple[str, ...]


# --------------------------------------------------------------------------- participant bridge


def _validate_participant_ids(participants: pd.DataFrame) -> tuple[str, ...]:
    if not isinstance(participants, pd.DataFrame):
        raise TypeError("participants must be a pandas DataFrame")
    if "athlete_id" not in participants.columns:
        raise ValueError("participants table must contain an 'athlete_id' column")
    raw_ids = participants["athlete_id"]
    if raw_ids.isna().any():
        raise ValueError("participants 'athlete_id' contains missing values")
    ids: list[str] = []
    for item in raw_ids:
        if not isinstance(item, str):
            raise ValueError(f"athlete_id values must be strings, got {item!r}")
        stripped = item.strip()
        if not stripped or stripped != item:
            raise ValueError(
                f"athlete_id must not be blank or have leading/trailing spaces: {item!r}"
            )
        if any(ch.isspace() or ch in "()," for ch in stripped):
            raise ValueError(f"athlete_id must not contain spaces, parentheses or commas: {item!r}")
        if stripped == BYE:
            raise ValueError(f"{BYE!r} is reserved for byes and cannot be an athlete_id")
        ids.append(stripped)
    if len(ids) < 2:
        raise ValueError(f"need at least 2 participants, got {len(ids)}")
    if len(set(ids)) != len(ids):
        dup = sorted({a for a in ids if ids.count(a) > 1})
        raise ValueError(f"participants table contains duplicate athlete_ids: {dup}")
    return tuple(ids)


def _coerce_numeric_column(df: pd.DataFrame, col: str) -> pd.Series:
    try:
        vals = pd.to_numeric(df[col], errors="raise").astype("float64")
    except (TypeError, ValueError) as err:
        raise ValueError(f"column {col!r} must contain numeric values") from err
    if not np.isfinite(vals.to_numpy()).all():
        raise ValueError(f"column {col!r} contains missing or non-finite values")
    return vals


def _select_and_validate_features(
    participants: pd.DataFrame, ids: tuple[str, ...]
) -> tuple[Literal["all", "overall"], pd.DataFrame, pd.Series]:
    cols = set(participants.columns)
    present_extra = [c for c in EXTRA_COLUMNS if c in cols]
    present_attr = [c for c in ATTRIBUTE_COLUMNS if c in cols]

    if present_extra:
        missing_extra = [c for c in EXTRA_COLUMNS if c not in cols]
        missing_attr = [c for c in ATTRIBUTE_COLUMNS if c not in cols]
        if missing_extra or missing_attr:
            raise ValueError(
                "incomplete feature columns for ridge/all (no silent imputation): "
                f"missing attributes {missing_attr}, extra {missing_extra}"
            )
        feature_set: Literal["all", "overall"] = "all"
    elif present_attr:
        missing_attr = [c for c in ATTRIBUTE_COLUMNS if c not in cols]
        if missing_attr:
            raise ValueError(
                "incomplete attribute columns for ridge/overall (no silent imputation): "
                f"missing {missing_attr}"
            )
        feature_set = "overall"
    elif "overall" in cols:
        feature_set = "overall"
    else:
        raise ValueError(
            "participants must provide either 'overall', all six attribute columns, or all six "
            f"attributes + {list(EXTRA_COLUMNS)}"
        )

    table = pd.DataFrame(index=pd.Index(ids, name="athlete_id"))
    for col in present_attr:
        s = _coerce_numeric_column(participants, col)
        if ((s < 1.0) | (s > 5.0)).any():
            raise ValueError(f"attribute {col!r} must be in [1, 5]")
        table[col] = s.to_numpy()

    if present_attr:
        computed_overall = table[list(ATTRIBUTE_COLUMNS)].mean(axis=1)
        if "overall" in cols:
            given_overall = _coerce_numeric_column(participants, "overall")
            if not np.allclose(given_overall.to_numpy(), computed_overall.to_numpy(), atol=1e-6):
                raise ValueError(
                    "provided 'overall' disagrees with mean of the six attribute columns"
                )
        table["overall"] = computed_overall
    else:
        given_overall = _coerce_numeric_column(participants, "overall")
        if ((given_overall < 1.0) | (given_overall > 5.0)).any():
            raise ValueError("column 'overall' must be in [1, 5]")
        table["overall"] = given_overall.to_numpy()

    if feature_set == "all":
        for col in EXTRA_COLUMNS:
            table[col] = _coerce_numeric_column(participants, col).to_numpy()
        if (table["weight_kg"] <= 0).any():
            raise ValueError("column 'weight_kg' must be > 0")
        if (table["best_rank"] < 1).any():
            raise ValueError("column 'best_rank' must be >= 1")
        if (table["mean_rank"] < table["best_rank"]).any():
            raise ValueError("column 'mean_rank' must be >= 'best_rank'")
        if (table["n_results"] < 1).any():
            raise ValueError("column 'n_results' must be >= 1")

    strength = table["overall"].rename("overall")
    return feature_set, table, strength


def _symmetric_pair_matrix_columns(
    table: pd.DataFrame, ids: tuple[str, ...], columns: tuple[str, ...]
) -> tuple[list[tuple[str, str]], np.ndarray]:
    """Build symmetric pair features for arbitrary athlete ids in ``columns`` order."""
    pairs = list(combinations(ids, 2))
    idx_map = {a: i for i, a in enumerate(table.index)}
    arr_a = table.iloc[[idx_map[a] for a, _ in pairs]]
    arr_b = table.iloc[[idx_map[b] for _, b in pairs]]
    feats = np.empty((len(pairs), len(columns)), dtype="float64")
    for j, col_name in enumerate(columns):
        if col_name.endswith("_absdiff"):
            base = col_name[: -len("_absdiff")]
            feats[:, j] = np.abs(arr_a[base].to_numpy() - arr_b[base].to_numpy())
        elif col_name.endswith("_sum"):
            base = col_name[: -len("_sum")]
            feats[:, j] = arr_a[base].to_numpy() + arr_b[base].to_numpy()
        else:  # pragma: no cover - guarded by feature_columns
            raise ValueError(f"unexpected feature column {col_name!r}")
    return pairs, feats


def build_problem_from_participants(
    participants: pd.DataFrame,
    *,
    k: float = K_MAIN,
    round_weights: Sequence[float] | None = None,
    first_only: bool = False,
    directory: Path | None = None,
) -> PreparedProblem:
    """Fit ``ridge/all`` or ``ridge/overall`` on ``data/anon`` and build a ``Problem``."""
    ids = _validate_participant_ids(participants)
    feature_set, athlete_feats, strength = _select_and_validate_features(participants, ids)
    cols = feature_columns(feature_set)
    source: Literal["ridge/all", "ridge/overall"] = (
        "ridge/all" if feature_set == "all" else "ridge/overall"
    )

    ratings = load_ratings(directory)
    if first_only:
        ratings = first_response_only(ratings)
    y_train = pair_summary(ratings).set_index("pair_id")["mean"]
    train_athletes = athlete_table(load_attributes(directory), load_results(directory))
    train_feats = pair_features(train_athletes).loc[y_train.index, list(cols)]

    estimator = make_estimator("ridge", None)
    estimator.fit(train_feats.to_numpy(dtype=float), y_train.to_numpy(dtype=float))

    pairs, x_pred = _symmetric_pair_matrix_columns(athlete_feats, ids, cols)
    raw_preds = np.asarray(estimator.predict(x_pred), dtype=float)
    clipped = np.clip(raw_preds, 1.0, 5.0)
    n_clipped = int(((clipped <= 1.0) | (clipped >= 5.0)).sum())

    index = pd.Index(ids, name="athlete_id")
    enjoyment = pd.DataFrame(np.nan, index=index, columns=index.copy())
    for (a, b), val in zip(pairs, clipped, strict=True):
        enjoyment.loc[a, b] = float(val)
        enjoyment.loc[b, a] = float(val)

    problem = make_problem(enjoyment, win_matrix(strength, k), round_weights)
    return PreparedProblem(
        problem=problem,
        strength=strength,
        enjoyment=enjoyment,
        source=source,
        n_clipped_pairs=n_clipped,
        warnings=(PROXY_WARNING, WIN_WARNING, MODEL_NOTES[source]),
        athlete_features=athlete_feats,
    )


def build_known_problem(
    athletes: Sequence[str] = ATHLETES,
    *,
    k: float = K_MAIN,
    round_weights: Sequence[float] | None = None,
    first_only: bool = False,
    directory: Path | None = None,
) -> PreparedProblem:
    """Build a ``Problem`` for a subset of ``A1``-``A8`` using real survey means (plan K-6)."""
    ids = tuple(athletes)
    if len(ids) < 2:
        raise ValueError(f"need at least 2 athletes, got {len(ids)}")
    if len(set(ids)) != len(ids):
        raise ValueError("athletes list contains duplicates")
    unknown = [a for a in ids if a not in ATHLETES]
    if unknown:
        raise ValueError(
            f"unknown athlete ids {unknown} (only {ATHLETES} have survey data; "
            "pass a participants DataFrame for new athletes)"
        )

    ratings = load_ratings(directory)
    if first_only:
        ratings = first_response_only(ratings)
    full_enjoyment = survey_enjoyment(ratings, directory)
    full_strength = real_strength(directory)

    enjoyment = full_enjoyment.loc[list(ids), list(ids)].copy()
    strength = full_strength.loc[list(ids)].copy()
    problem = make_problem(enjoyment, win_matrix(strength, k), round_weights)
    return PreparedProblem(
        problem=problem,
        strength=strength,
        enjoyment=enjoyment,
        source="survey_mean",
        n_clipped_pairs=0,
        warnings=(PROXY_WARNING, WIN_WARNING),
    )


def extract_constraints_from_participants(participants: pd.DataFrame) -> Constraints | None:
    """Extract optional ``seed`` (1..S) and ``group`` columns from a participants table."""
    if not isinstance(participants, pd.DataFrame):
        raise TypeError("participants must be a pandas DataFrame")
    has_seed = "seed" in participants.columns
    has_group = "group" in participants.columns
    if not has_seed and not has_group:
        return None

    ids = _validate_participant_ids(participants)
    seed_pairs: list[tuple[int, str]] = []
    if has_seed:
        for aid, raw in zip(ids, participants["seed"], strict=True):
            if pd.isna(raw) or (isinstance(raw, str) and raw.strip() == ""):
                continue
            if isinstance(raw, bool):
                raise ValueError(f"seed for {aid!r} must be an integer >= 1, got {raw!r}")
            try:
                num = float(raw)
            except (TypeError, ValueError) as err:
                raise ValueError(f"seed for {aid!r} must be an integer >= 1, got {raw!r}") from err
            if not math.isfinite(num) or num < 1 or not num.is_integer():
                raise ValueError(f"seed for {aid!r} must be an integer >= 1, got {raw!r}")
            seed_pairs.append((int(num), aid))

    ranks = [r for r, _ in seed_pairs]
    if len(set(ranks)) != len(ranks):
        raise ValueError(f"duplicate seed numbers: {sorted(ranks)}")
    if ranks and sorted(ranks) != list(range(1, len(ranks) + 1)):
        raise ValueError(f"seeds must be contiguous 1..{len(ranks)}, got {sorted(ranks)}")
    seeds = tuple(aid for _, aid in sorted(seed_pairs))

    groups: dict[str, str] = {}
    if has_group:
        for aid, raw in zip(ids, participants["group"], strict=True):
            if pd.isna(raw):
                continue
            label = str(raw).strip()
            if label:
                groups[aid] = label

    if not seeds and not groups:
        return None
    return Constraints(seeds=seeds, groups=groups or None)


# --------------------------------------------------------------------------- parsing, score, rec


def parse_bracket(text: str) -> tuple[str, ...]:
    """Parse nested or flat bracket text such as ``'((A1 BYE) (A2 A3))'`` into a slot tuple."""
    if not isinstance(text, str):
        raise TypeError("bracket text must be a str")
    tokens = tuple(text.replace("(", " ").replace(")", " ").replace(",", " ").split())
    if not tokens:
        raise ValueError("bracket string is empty")
    return _validate(tokens)


def _baseline_stats(
    problem: Problem,
    constraints: Constraints | None,
    baseline_samples: int,
    seed: int,
) -> tuple[Literal["exact", "mc_estimate"], int, float, float, pd.DataFrame | None, np.ndarray]:
    if problem.n <= _EXHAUSTIVE_MAX_N:
        table = exhaustive_search(problem, constraints)
        s = summarize(table)
        scores = table["score"].to_numpy(dtype=float)
        return "exact", s["n_brackets"], s["mean"], s["std"], table, scores

    rng = np.random.default_rng([_BASELINE_STREAM, int(seed)])
    space = _Space(problem, constraints, rng)
    scores = np.array(
        [problem.score_indices(space.random_bracket()) for _ in range(baseline_samples)],
        dtype=float,
    )
    return (
        "mc_estimate",
        baseline_samples,
        float(scores.mean()),
        float(scores.std(ddof=1)) if len(scores) > 1 else 0.0,
        None,
        scores,
    )


def _resolve_constraints(
    participants: pd.DataFrame | None, constraints: Constraints | None
) -> Constraints | None:
    if constraints is not None:
        return constraints
    if participants is not None:
        return extract_constraints_from_participants(participants)
    return None


def score_fixture(
    bracket: Sequence[str] | str,
    *,
    participants: pd.DataFrame | None = None,
    constraints: Constraints | None = None,
    k: float = K_MAIN,
    round_weights: Sequence[float] | None = None,
    baseline_samples: int = 2_000,
    seed: int = 0,
    first_only: bool = False,
    directory: Path | None = None,
) -> ScoreReport:
    """Score a caller-supplied fixture (preserving bye placement) against a random baseline."""
    bracket_tuple = parse_bracket(bracket) if isinstance(bracket, str) else _validate(bracket)
    real_athletes = tuple(a for a in bracket_tuple if a != BYE)

    if participants is not None:
        p_ids = _validate_participant_ids(participants)
        if set(p_ids) != set(real_athletes):
            raise ValueError(
                "participants athlete_ids do not match athletes in bracket: "
                f"only in participants={sorted(set(p_ids) - set(real_athletes))}, "
                f"only in bracket={sorted(set(real_athletes) - set(p_ids))}"
            )
        prepared = build_problem_from_participants(
            participants, k=k, round_weights=round_weights,
            first_only=first_only, directory=directory,
        )
    else:
        prepared = build_known_problem(
            real_athletes, k=k, round_weights=round_weights,
            first_only=first_only, directory=directory,
        )

    eff_constraints = _resolve_constraints(participants, constraints)
    viol = violations(bracket_tuple, eff_constraints) if eff_constraints is not None else ()
    base_cons = eff_constraints if (eff_constraints is not None and not viol) else None

    problem = prepared.problem
    score = problem.score(bracket_tuple)
    breakdown = problem.breakdown(bracket_tuple)
    basis, n_ref, rand_mean, rand_std, table, scores_arr = _baseline_stats(
        problem, base_cons, baseline_samples, seed
    )

    if table is not None:
        can = canonical(bracket_tuple)
        match = table.loc[table["bracket"] == can, "rank"]
        rank: int | None = int(match.iloc[0]) if not match.empty else None
        pct = float(np.mean(scores_arr <= score + 1e-12) * 100.0)
    else:
        rank = None
        pct = float(np.mean(scores_arr <= score + 1e-12) * 100.0)

    sens_rows = []
    for k_val in K_VALUES:
        p_k = prepared.rebuild_for_k(k_val)
        sc_k = p_k.score(bracket_tuple)
        _, _, m_k, _, tbl_k, _ = _baseline_stats(p_k, base_cons, baseline_samples, seed)
        row_k: dict[str, float | int | None] = {
            "k": float(k_val),
            "score": sc_k,
            "random_mean": m_k,
            "gain_vs_random": sc_k - m_k,
        }
        if tbl_k is not None:
            can = canonical(bracket_tuple)
            m_rank = tbl_k.loc[tbl_k["bracket"] == can, "rank"]
            row_k["rank"] = int(m_rank.iloc[0]) if not m_rank.empty else None
        sens_rows.append(row_k)

    return ScoreReport(
        bracket=bracket_tuple,
        canonical_bracket=canonical(bracket_tuple),
        n_athletes=problem.n,
        n_byes=problem.n_byes,
        n_matches=problem.n_matches,
        k=float(k),
        round_weights=problem.round_weights,
        score=score,
        score_per_match=score / problem.n_matches,
        breakdown=breakdown,
        source=prepared.source,
        n_clipped_pairs=prepared.n_clipped_pairs,
        violations=viol,
        baseline_basis=basis,
        n_brackets_or_samples=n_ref,
        random_mean=rand_mean,
        random_std=rand_std,
        gain_vs_random=score - rand_mean,
        gain_per_match=(score - rand_mean) / problem.n_matches,
        rank=rank,
        percentile_above_or_equal=pct,
        k_sensitivity=pd.DataFrame(sens_rows),
        warnings=prepared.warnings,
    )


def recommend_fixture(
    *,
    athletes: Sequence[str] | None = None,
    participants: pd.DataFrame | None = None,
    constraints: Constraints | None = None,
    k: float = K_MAIN,
    round_weights: Sequence[float] | None = None,
    budget: int = 2_000,
    baseline_samples: int = 2_000,
    seed: int = 0,
    first_only: bool = False,
    directory: Path | None = None,
) -> RecommendReport:
    """Recommend the highest-enjoyment bracket (exhaustive for ``N<=8``, hill climb above)."""
    if athletes is not None and participants is not None:
        raise ValueError("pass either 'athletes' or 'participants', not both")
    if participants is not None:
        prepared = build_problem_from_participants(
            participants, k=k, round_weights=round_weights,
            first_only=first_only, directory=directory,
        )
    else:
        chosen = ATHLETES if athletes is None else athletes
        prepared = build_known_problem(
            chosen, k=k, round_weights=round_weights,
            first_only=first_only, directory=directory,
        )

    eff_constraints = _resolve_constraints(participants, constraints)
    problem = prepared.problem

    if problem.n <= _EXHAUSTIVE_MAX_N:
        table = exhaustive_search(problem, eff_constraints)
        summ = summarize(table)
        best_bracket = summ["best_bracket"]
        best_score = summ["best_score"]
        solver: Literal["exhaustive", "hill_climb"] = "exhaustive"
        exact = True
        evaluations = summ["n_brackets"]
        basis: Literal["exact", "mc_estimate"] = "exact"
        n_ref = summ["n_brackets"]
        rand_mean = summ["mean"]
        rand_std = summ["std"]
        scores_arr = table["score"].to_numpy(dtype=float)
    else:
        res = hill_climb(problem, budget=budget, seed=seed, constraints=eff_constraints)
        best_bracket = res.bracket
        best_score = res.score
        solver = "hill_climb"
        exact = False
        evaluations = res.evaluations
        basis, n_ref, rand_mean, rand_std, _, scores_arr = _baseline_stats(
            problem, eff_constraints, baseline_samples, seed
        )

    breakdown = problem.breakdown(best_bracket)
    pct = float(np.mean(scores_arr <= best_score + 1e-12) * 100.0)

    sens_rows = []
    for k_val in K_VALUES:
        p_k = prepared.rebuild_for_k(k_val)
        sc_k = p_k.score(best_bracket)
        _, _, m_k, _, tbl_k, _ = _baseline_stats(p_k, eff_constraints, baseline_samples, seed)
        row_k: dict[str, float | int] = {
            "k": float(k_val),
            "score": sc_k,
            "random_mean": m_k,
            "gain_vs_random": sc_k - m_k,
        }
        if tbl_k is not None:
            s_k = summarize(tbl_k)
            row_k["cell_best_score"] = s_k["best_score"]
            row_k["rank"] = int(tbl_k.loc[tbl_k["bracket"] == best_bracket, "rank"].iloc[0])
            row_k["regret"] = max(0.0, s_k["best_score"] - sc_k)
        sens_rows.append(row_k)

    return RecommendReport(
        bracket=best_bracket,
        n_athletes=problem.n,
        n_byes=problem.n_byes,
        n_matches=problem.n_matches,
        k=float(k),
        round_weights=problem.round_weights,
        score=best_score,
        score_per_match=best_score / problem.n_matches,
        breakdown=breakdown,
        source=prepared.source,
        n_clipped_pairs=prepared.n_clipped_pairs,
        solver=solver,
        exact=exact,
        evaluations=evaluations,
        constraints_applied=eff_constraints is not None,
        baseline_basis=basis,
        n_brackets_or_samples=n_ref,
        random_mean=rand_mean,
        random_std=rand_std,
        gain_vs_random=best_score - rand_mean,
        gain_per_match=(best_score - rand_mean) / problem.n_matches,
        percentile_above_or_equal=pct,
        k_sensitivity=pd.DataFrame(sens_rows),
        warnings=prepared.warnings,
    )


# --------------------------------------------------------------------------- CLI & formatting


def format_score_report(rep: ScoreReport) -> str:
    lines = [*rep.warnings, ""]
    lines.extend(
        [
            f"Fixture: {format_bracket(rep.bracket)}",
            f"Canonical: {format_bracket(rep.canonical_bracket)}",
            f"Participants: N={rep.n_athletes} athletes, {rep.n_byes} bye(s), "
            f"{rep.n_matches} matches | source={rep.source} (clipped pairs={rep.n_clipped_pairs})",
            f"Setting: k={rep.k:g}, round_weights={rep.round_weights}",
            f"Expected total enjoyment: {rep.score:.6f} ({rep.score_per_match:.6f} per match)",
            "Round breakdown: "
            + ", ".join(f"round_{i + 1}={v:.4f}" for i, v in enumerate(rep.breakdown)),
            f"Baseline ({rep.baseline_basis}, n={rep.n_brackets_or_samples}): "
            f"mean={rep.random_mean:.6f}, std={rep.random_std:.6f}, "
            f"gain={rep.gain_vs_random:+.6f} ({rep.gain_per_match:+.6f}/match)",
            (f"Rank: {rep.rank}/{rep.n_brackets_or_samples} | " if rep.rank is not None else "")
            + f"Percentile (>=): {rep.percentile_above_or_equal:.2f}%",
            "Constraints: "
            + ("feasible / none violated" if not rep.violations else "; ".join(rep.violations)),
            "",
            "k sensitivity:",
            rep.k_sensitivity.to_string(index=False, float_format=lambda v: f"{v:.6f}"),
        ]
    )
    return "\n".join(lines)


def format_recommend_report(rep: RecommendReport) -> str:
    lines = [*rep.warnings, ""]
    lines.extend(
        [
            f"Recommended fixture: {format_bracket(rep.bracket)}",
            f"Participants: N={rep.n_athletes} athletes, {rep.n_byes} bye(s), "
            f"{rep.n_matches} matches | source={rep.source} (clipped pairs={rep.n_clipped_pairs})",
            f"Solver: {rep.solver} (exact={rep.exact}, evaluations={rep.evaluations}, "
            f"constraints={rep.constraints_applied})",
            f"Setting: k={rep.k:g}, round_weights={rep.round_weights}",
            f"Expected total enjoyment: {rep.score:.6f} ({rep.score_per_match:.6f} per match)",
            "Round breakdown: "
            + ", ".join(f"round_{i + 1}={v:.4f}" for i, v in enumerate(rep.breakdown)),
            f"Baseline ({rep.baseline_basis}, n={rep.n_brackets_or_samples}): "
            f"mean={rep.random_mean:.6f}, std={rep.random_std:.6f}, "
            f"gain={rep.gain_vs_random:+.6f} ({rep.gain_per_match:+.6f}/match)",
            f"Percentile (>=): {rep.percentile_above_or_equal:.2f}%",
            "",
            "k sensitivity:",
            rep.k_sensitivity.to_string(index=False, float_format=lambda v: f"{v:.6f}"),
        ]
    )
    return "\n".join(lines)


def _parse_groups_arg(text: str | None) -> dict[str, str] | None:
    if not text:
        return None
    groups: dict[str, str] = {}
    for item in text.split(","):
        part = item.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"--groups entries must have form athlete=group, got {part!r}")
        aid, label = (s.strip() for s in part.split("=", 1))
        if not aid or not label:
            raise ValueError(f"invalid --groups entry {part!r}")
        groups[aid] = label
    return groups or None


def _parse_seeds_arg(text: str | None) -> tuple[str, ...]:
    if not text:
        return ()
    return tuple(s.strip() for s in text.split(",") if s.strip())


def _build_cli_constraints(
    seeds_arg: str | None, groups_arg: str | None
) -> Constraints | None:
    seeds = _parse_seeds_arg(seeds_arg)
    groups = _parse_groups_arg(groups_arg)
    if not seeds and not groups:
        return None
    return Constraints(seeds=seeds, groups=groups)


def _read_participants_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"athlete_id": str, "group": str}, encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m kyokushinai.recommend",
        description="Score a tournament fixture or recommend the highest-enjoyment fixture.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    for name in ("score", "recommend"):
        p = sub.add_parser(name)
        if name == "score":
            p.add_argument(
                "--bracket", required=True, help="Bracket string, e.g. '((A1 BYE) ...)'"
            )
            p.add_argument("--participants", type=Path, default=None, help="Participants CSV path")
        else:
            src = p.add_mutually_exclusive_group()
            src.add_argument("--athletes", default=None, help="Comma-separated known ids (A1..A8)")
            src.add_argument(
                "--participants", type=Path, default=None, help="Participants CSV path"
            )
            p.add_argument("--budget", type=int, default=2_000, help="hill_climb budget for N > 8")
        p.add_argument("--seeds", default=None, help="Comma-separated seed order")
        p.add_argument("--groups", default=None, help="Comma-separated athlete=group pairs")
        p.add_argument("--k", type=float, default=K_MAIN)
        p.add_argument(
            "--doubling", action="store_true", help="Use doubling round weights 1,2,4,..."
        )
        p.add_argument("--first-response-only", action="store_true", dest="first_only")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--baseline-samples", type=int, default=2_000)

    args = parser.parse_args(argv)
    constraints = _build_cli_constraints(args.seeds, args.groups)
    participants = _read_participants_csv(args.participants) if args.participants else None

    if args.command == "score":
        bracket = parse_bracket(args.bracket)
        n_real = sum(1 for a in bracket if a != BYE)
        weights = doubling_weights(n_real) if args.doubling else None
        rep = score_fixture(
            bracket,
            participants=participants,
            constraints=constraints,
            k=args.k,
            round_weights=weights,
            baseline_samples=args.baseline_samples,
            seed=args.seed,
            first_only=args.first_only,
        )
        print(format_score_report(rep))
        return 0

    athletes = _parse_seeds_arg(args.athletes) if args.athletes else None
    n_real = (
        len(participants)
        if participants is not None
        else (len(athletes) if athletes is not None else len(ATHLETES))
    )
    weights = doubling_weights(n_real) if args.doubling else None
    rec = recommend_fixture(
        athletes=athletes,
        participants=participants,
        constraints=constraints,
        k=args.k,
        round_weights=weights,
        budget=args.budget,
        baseline_samples=args.baseline_samples,
        seed=args.seed,
        first_only=args.first_only,
    )
    print(format_recommend_report(rec))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
