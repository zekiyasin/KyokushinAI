"""Evaluation protocol for pair-level enjoyment models (plan item f1-01).

Target
    The quantity every model predicts is the **mean survey rating of a pair** (a real measurement,
    AGENTS §5 #2). Individual ratings are only ever averaged into such pair means; which ratings go
    into a mean is decided by the protocol below.

Protocols (each answers a different question; their numbers must not be compared as if they were
the same thing)

``athlete_out`` (one fold per athlete, 8 folds on the real data)
    *Can the model predict pairs that involve an athlete it has never seen?* Test set: the 7 pairs
    of the held-out athlete. Training set: only the 21 pairs that do **not** contain that athlete,
    so not a single rating of the held-out athlete is visible during training. Every pair is in
    the test set of exactly two folds (once per member), which is why pooling out-of-fold
    predictions is not done here (each pair would be counted twice, with two different models).

``pair_out`` (one fold per pair, 28 folds)
    *Can the model predict a pair whose ratings it has never seen, when both athletes are known
    from other pairs?* Test set: 1 pair; training set: the other 27 pairs. No rating row of the
    test pair is in training.

``respondent_grouped`` (K folds over respondent ids, seeded)
    *Do the pair means estimated from one group of respondents carry over to new respondents?*
    All 28 pairs are on both sides; what is held out is **people**. The training target is the pair
    mean over the training respondents, the test target the pair mean over the held-out
    respondents. Every response of one ``respondent_id`` stays on one side (R02 with two, R29 with
    three responses, plan K-5). This protocol measures generalisation to new raters on the *same*
    pairs, not to new pairs or athletes; a model that memorises pair means scores well here and
    may still fail ``athlete_out`` / ``pair_out``. The held-out pair means are noisy (a few
    respondents each), so the achievable MAE has a floor set by rater disagreement (f1-02).

In ``athlete_out`` and ``pair_out`` the same respondents rate training and test pairs. That is
intended: those protocols ask about new pairs for the same audience, and the target of a pair is
its mean over the whole panel.

Predictor interface
    A predictor is any callable ``predictor(train, test_pairs) -> predictions``:

    * ``train`` -- ``pd.Series`` of float training targets, indexed by ``pair_id`` (index name
      ``"pair_id"``, series name ``"target"``), sorted by pair id. A fresh copy is passed for each
      fold, so mutating it cannot affect other folds.
    * ``test_pairs`` -- ``tuple[str, ...]`` of pair ids to predict.
    * returns -- array-like of floats in the order of ``test_pairs``, or a ``pd.Series`` indexed by
      exactly those pair ids (it is re-ordered by index).

    Test targets are computed by :func:`evaluate_fold` *after* the predictor has returned and are
    never passed to it, so a predictor cannot see them through this interface. Feature-based
    models carry their own pair_id -> feature table (built from attributes / results, which
    contain no survey rating) in a closure or as an attribute; the interface does not restrict
    that. An optional ``name`` attribute is used as the label in results; a predictor may set
    ``constant = True`` to declare that it ignores ``test_pairs`` (see Spearman below).

Metrics
    * MAE per fold; summary is the mean over folds with the sample standard deviation (ddof=1)
      and the number of folds. A single split is never reported on its own (AGENTS §5 #4).
    * Spearman rank correlation (average ranks for ties). It is NaN, never 0 or another stand-in,
      when fewer than two points are present or either side is constant.

      - ``athlete_out`` and ``respondent_grouped``: computed **per fold** (7 and 28 test points),
        summarised as mean, std (ddof=1) and the number of folds where it was defined. Folds with
        NaN are excluded from the mean and counted separately (``spearman_n`` vs ``n_folds``).
      - ``pair_out``: one test point per fold, so per-fold Spearman is undefined; a single
        **pooled out-of-fold** Spearman over the 28 predictions is reported instead
        (``spearman_kind == "pooled_oof"``; std is NaN; ``spearman_n`` = points, 0 if NaN).
        Caveat: in leave-one-out every training set lacks exactly the held-out value, which biases
        pooled correlations downward. For the grand mean the out-of-fold prediction is
        ``(S - y_i) / 27``, a perfect *negative* rank correlation (-1) by construction, although
        the predictor carries no ranking information at all. Therefore a predictor declaring
        ``constant = True`` gets NaN for pooled Spearman. Non-constant predictors that shrink
        towards the training mean (e.g. the athlete-mean baseline) suffer a weaker form of the
        same bias; compare models to that baseline, not only to 0.

      The kind of Spearman is fixed by the protocol, not selectable by the caller, so it cannot be
      chosen after seeing results (AGENTS §5 #7).

Baselines
    :class:`GrandMean` and :class:`AthleteMean`, with the same interface as any model, and
    :class:`PairMean` for ``respondent_grouped`` only (see :func:`baselines_for`).

Reading the spread
    ``n`` is a fold count and every std is a spread over folds (or over runs). Folds share
    training data and are not independent, so no standard error, confidence interval or p-value
    should be derived from these numbers.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

Protocol = Literal["athlete_out", "pair_out", "respondent_grouped"]
PROTOCOLS: tuple[str, ...] = ("athlete_out", "pair_out", "respondent_grouped")
SpearmanKind = Literal["per_fold", "pooled_oof"]
_SPEARMAN_KIND: dict[str, SpearmanKind] = {
    "athlete_out": "per_fold",
    "pair_out": "pooled_oof",
    "respondent_grouped": "per_fold",
}

Predictor = Callable[[pd.Series, tuple[str, ...]], Any]
"""``predictor(train_targets, test_pairs) -> predictions``; see the module docstring."""

FOLD_COLUMNS: tuple[str, ...] = (
    "fold",
    "held_out",
    "n_train_pairs",
    "n_test_pairs",
    "n_train_ratings",
    "n_test_ratings",
    "mae",
    "spearman",
)


# --- metrics ---------------------------------------------------------------------------------


def mae(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Mean absolute error; raises on empty or mismatched input."""
    t = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    if t.shape != p.shape or t.ndim != 1 or t.size == 0:
        raise ValueError(f"mae needs equal-length non-empty 1-D inputs, got {t.shape} {p.shape}")
    return float(np.mean(np.abs(t - p)))


def spearman(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Spearman rank correlation with average ranks for ties.

    NaN when there are fewer than two points or either input is constant: the correlation is
    undefined there, and returning 0 would read as "no relation" instead of "no information".
    """
    t = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    if t.shape != p.shape or t.ndim != 1:
        raise ValueError(f"spearman needs two equal-length 1-D inputs, got {t.shape} {p.shape}")
    if t.size < 2:
        return float("nan")
    rt = pd.Series(t).rank(method="average").to_numpy() - (t.size + 1) / 2
    rp = pd.Series(p).rank(method="average").to_numpy() - (p.size + 1) / 2
    denom = np.sqrt(np.sum(rt**2) * np.sum(rp**2))
    if denom == 0:
        return float("nan")
    return float(np.sum(rt * rp) / denom)


# --- folds -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Fold:
    """One train/test split.

    ``train_respondents`` / ``test_respondents`` are ``None`` when all respondents are used on
    that side (``athlete_out``, ``pair_out``).
    """

    index: int
    held_out: str
    train_pairs: tuple[str, ...]
    test_pairs: tuple[str, ...]
    train_respondents: tuple[str, ...] | None = None
    test_respondents: tuple[str, ...] | None = None


def _athlete_key(athlete: str) -> int:
    return int(athlete[1:])


def _pair_athletes(pair: str) -> tuple[str, str]:
    a, b = pair.split("-")
    return a, b


def _pairs_and_athletes(ratings: pd.DataFrame) -> tuple[tuple[str, ...], tuple[str, ...]]:
    pairs = tuple(sorted(ratings["pair_id"].unique()))
    athletes = set(ratings["athlete_a"]) | set(ratings["athlete_b"])
    return pairs, tuple(sorted(athletes, key=_athlete_key))


def athlete_out_folds(ratings: pd.DataFrame) -> list[Fold]:
    """One fold per athlete: test = its pairs, train = pairs without it. Deterministic."""
    pairs, athletes = _pairs_and_athletes(ratings)
    folds = []
    for i, athlete in enumerate(athletes):
        test = tuple(p for p in pairs if athlete in _pair_athletes(p))
        train = tuple(p for p in pairs if athlete not in _pair_athletes(p))
        folds.append(Fold(i, athlete, train, test))
    return folds


def pair_out_folds(ratings: pd.DataFrame) -> list[Fold]:
    """One fold per pair: test = that pair, train = all other pairs. Deterministic."""
    pairs, _ = _pairs_and_athletes(ratings)
    return [
        Fold(i, pair, tuple(p for p in pairs if p != pair), (pair,)) for i, pair in enumerate(pairs)
    ]


def respondent_folds(ratings: pd.DataFrame, n_folds: int, seed: int) -> list[Fold]:
    """Group K-fold over ``respondent_id``; all pairs on both sides.

    The distinct respondent ids (sorted) are permuted with ``np.random.default_rng(seed)`` and cut
    into ``n_folds`` near-equal groups (``np.array_split``). Groups are balanced by number of
    respondents, not responses: a respondent with several responses moves as one unit.
    """
    if seed is None:
        raise ValueError("respondent_folds needs an explicit integer seed")
    respondents = np.array(sorted(ratings["respondent_id"].unique()))
    if not 2 <= n_folds <= respondents.size:
        raise ValueError(f"n_folds must be in 2..{respondents.size}, got {n_folds}")
    pairs, _ = _pairs_and_athletes(ratings)
    order = np.random.default_rng(seed).permutation(respondents.size)
    groups = np.array_split(respondents[order], n_folds)
    folds = []
    for i, group in enumerate(groups):
        test = tuple(sorted(group))
        held = set(test)
        train = tuple(r for r in respondents if r not in held)
        folds.append(Fold(i, " ".join(test), pairs, pairs, train, test))
    return folds


def make_folds(
    ratings: pd.DataFrame, protocol: str, *, n_folds: int = 5, seed: int | None = None
) -> list[Fold]:
    """Folds for ``protocol``; ``n_folds`` and ``seed`` are used only by ``respondent_grouped``."""
    if protocol == "athlete_out":
        return athlete_out_folds(ratings)
    if protocol == "pair_out":
        return pair_out_folds(ratings)
    if protocol == "respondent_grouped":
        if seed is None:
            raise ValueError("respondent_grouped is random: pass seed")
        return respondent_folds(ratings, n_folds, seed)
    raise ValueError(f"unknown protocol {protocol!r}; choose one of {PROTOCOLS}")


# --- targets ---------------------------------------------------------------------------------


def _rows(ratings: pd.DataFrame, pairs, respondents) -> pd.DataFrame:
    mask = ratings["pair_id"].isin(pairs)
    if respondents is not None:
        mask &= ratings["respondent_id"].isin(respondents)
    return ratings.loc[mask]


def _pair_means(rows: pd.DataFrame, pairs: tuple[str, ...]) -> pd.Series:
    means = rows.groupby("pair_id")["rating"].mean().astype(float)
    missing = sorted(set(pairs) - set(means.index))
    if missing:
        raise ValueError(f"no ratings for pairs {missing[:5]} on this side of the split")
    out = means.reindex(sorted(pairs))
    out.index.name = "pair_id"
    out.name = "target"
    return out


def training_targets(ratings: pd.DataFrame, fold: Fold) -> pd.Series:
    """Training targets: mean rating per training pair over the training respondents only."""
    rows = _rows(ratings, fold.train_pairs, fold.train_respondents)
    return _pair_means(rows, fold.train_pairs)


def held_out_targets(ratings: pd.DataFrame, fold: Fold) -> pd.Series:
    """Test targets: mean rating per test pair over the test respondents only."""
    rows = _rows(ratings, fold.test_pairs, fold.test_respondents)
    return _pair_means(rows, fold.test_pairs)


def _check_disjoint(fold: Fold) -> None:
    if fold.train_respondents is None:
        shared = set(fold.train_pairs) & set(fold.test_pairs)
        if shared:
            raise AssertionError(f"fold {fold.index}: pairs on both sides {sorted(shared)}")
    else:
        shared = set(fold.train_respondents) & set(fold.test_respondents or ())
        if shared:
            raise AssertionError(f"fold {fold.index}: respondents on both sides {sorted(shared)}")


# --- evaluation ------------------------------------------------------------------------------


def predictor_name(predictor: Predictor) -> str:
    return str(getattr(predictor, "name", getattr(predictor, "__name__", type(predictor).__name__)))


def _align(raw: Any, test_pairs: tuple[str, ...], name: str) -> np.ndarray:
    if isinstance(raw, pd.Series):
        if set(raw.index) != set(test_pairs) or raw.index.has_duplicates:
            raise ValueError(f"{name}: returned Series index does not match test_pairs")
        values = raw.reindex(list(test_pairs)).to_numpy(dtype=float)
    else:
        values = np.asarray(raw, dtype=float).reshape(-1)
    if values.shape != (len(test_pairs),):
        raise ValueError(f"{name}: expected {len(test_pairs)} predictions, got {values.shape}")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name}: predictions must be finite")
    return values


@dataclass(frozen=True)
class FoldOutput:
    """Predictions and targets of one fold (``y_pred`` / ``y_true`` aligned to ``test_pairs``)."""

    fold: Fold
    y_pred: np.ndarray
    y_true: np.ndarray
    n_train_ratings: int
    n_test_ratings: int


def evaluate_fold(predictor: Predictor, ratings: pd.DataFrame, fold: Fold) -> FoldOutput:
    """Fit-and-predict on one fold. The predictor sees only training targets and test pair ids."""
    _check_disjoint(fold)
    train = training_targets(ratings, fold)
    n_train = len(_rows(ratings, fold.train_pairs, fold.train_respondents))
    raw = predictor(train.copy(), tuple(fold.test_pairs))
    y_pred = _align(raw, fold.test_pairs, predictor_name(predictor))
    # Test targets are computed only after the predictor has returned.
    truth = held_out_targets(ratings, fold).reindex(list(fold.test_pairs))
    n_test = len(_rows(ratings, fold.test_pairs, fold.test_respondents))
    return FoldOutput(fold, y_pred, truth.to_numpy(dtype=float), n_train, n_test)


@dataclass(frozen=True)
class Summary:
    """Fold-level summary.

    ``mae_mean`` / ``mae_std`` (ddof=1) / ``mae_n`` (folds). For ``spearman_kind == "per_fold"``:
    ``spearman`` is the mean over folds where it is defined, ``spearman_std`` their std (ddof=1),
    ``spearman_n`` how many folds were defined (out of ``n_folds``). For ``"pooled_oof"``:
    ``spearman`` is one correlation over all out-of-fold predictions, ``spearman_std`` is NaN and
    ``spearman_n`` the number of pooled points (0 when the value is NaN).
    """

    predictor: str
    protocol: str
    n_folds: int
    mae_mean: float
    mae_std: float
    mae_n: int
    spearman_kind: SpearmanKind
    spearman: float
    spearman_std: float
    spearman_n: int


@dataclass(frozen=True)
class EvalResult:
    """``folds``: one row per fold (columns :data:`FOLD_COLUMNS`); ``predictions``: one row per
    (fold, test pair) with ``y_true`` / ``y_pred``; ``summary``: :class:`Summary`."""

    folds: pd.DataFrame
    predictions: pd.DataFrame
    summary: Summary


def _std(values: np.ndarray) -> float:
    return float(np.std(values, ddof=1)) if values.size >= 2 else float("nan")


def evaluate(
    predictor: Predictor,
    ratings: pd.DataFrame,
    protocol: str,
    *,
    n_folds: int = 5,
    seed: int | None = None,
) -> EvalResult:
    """Run ``predictor`` under ``protocol`` on ``ratings`` (e.g. ``load_ratings()`` or
    ``first_response_only(load_ratings())``). ``seed`` is required for ``respondent_grouped`` and
    ignored otherwise; ``n_folds`` is used only there."""
    name = predictor_name(predictor)
    kind = _SPEARMAN_KIND.get(protocol)
    folds = make_folds(ratings, protocol, n_folds=n_folds, seed=seed)
    fold_rows, pred_rows = [], []
    for fold in folds:
        out = evaluate_fold(predictor, ratings, fold)
        rho = spearman(out.y_true, out.y_pred) if kind == "per_fold" else float("nan")
        fold_rows.append(
            {
                "fold": fold.index,
                "held_out": fold.held_out,
                "n_train_pairs": len(fold.train_pairs),
                "n_test_pairs": len(fold.test_pairs),
                "n_train_ratings": out.n_train_ratings,
                "n_test_ratings": out.n_test_ratings,
                "mae": mae(out.y_true, out.y_pred),
                "spearman": rho,
            }
        )
        for pair, t, p in zip(fold.test_pairs, out.y_true, out.y_pred, strict=True):
            pred_rows.append({"fold": fold.index, "pair_id": pair, "y_true": t, "y_pred": p})

    fold_df = pd.DataFrame(fold_rows, columns=list(FOLD_COLUMNS))
    pred_df = pd.DataFrame(pred_rows, columns=["fold", "pair_id", "y_true", "y_pred"])
    maes = fold_df["mae"].to_numpy(dtype=float)
    if kind == "pooled_oof":
        if getattr(predictor, "constant", False):
            rho, rho_n = float("nan"), 0
        else:
            rho, rho_n = spearman(pred_df["y_true"], pred_df["y_pred"]), len(pred_df)
        rho_std = float("nan")
    else:
        defined = fold_df["spearman"].dropna().to_numpy(dtype=float)
        rho = float(defined.mean()) if defined.size else float("nan")
        rho_std, rho_n = _std(defined), int(defined.size)
    summary = Summary(
        predictor=name,
        protocol=protocol,
        n_folds=len(folds),
        mae_mean=float(maes.mean()),
        mae_std=_std(maes),
        mae_n=int(maes.size),
        spearman_kind=kind,  # type: ignore[arg-type]
        spearman=rho,
        spearman_std=rho_std,
        spearman_n=rho_n,
    )
    return EvalResult(fold_df, pred_df, summary)


# --- several seeds ---------------------------------------------------------------------------

SPLIT_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
"""Split seeds for ``respondent_grouped`` from f1-04 on (coordinator decision: 5 seeds x 5 folds,
fixed before any model result was seen)."""

PredictorFactory = Callable[[int | None], Predictor]
"""``factory(model_seed) -> Predictor``; deterministic predictors ignore the seed."""


@dataclass(frozen=True)
class MultiSummary:
    """Summary over several runs; a run is one (split seed, model seed) combination.

    ``split_seeds`` is ``(None,)`` for the deterministic protocols and ``model_seeds`` is
    ``(None,)`` for deterministic predictors, so only real sources of randomness are crossed.

    MAE: ``mae_mean`` is the mean over all fold rows of all runs (equal to the mean of the
    seed-averaged fold MAEs, since every run has the same folds). ``mae_fold_std`` (ddof=1) and
    ``mae_fold_n`` are taken over the fold MAEs *averaged over model seeds*
    (:func:`seed_averaged_fold_mae`), so ``mae_fold_n`` is the number of distinct folds (8, 28, or
    5 x split seeds), not folds x model seeds. (Until the f1-04 review they were taken over all
    fold rows, e.g. n = 40 / 125 / 140; changed so n is not read as a sample size.)
    ``mae_run_std`` = std (ddof=1) of the per-run mean MAE over ``n_runs`` runs.

    Spearman, ``per_fold``: ``spearman`` = mean of the defined fold values of all runs,
    ``spearman_fold_std`` / ``spearman_fold_n`` over those folds, ``spearman_run_std`` /
    ``spearman_run_n`` over the per-run means that are defined. ``pooled_oof``: one pooled value
    per run; ``spearman`` = their mean, ``spearman_fold_std`` NaN and ``spearman_fold_n`` 0,
    ``spearman_run_std`` / ``spearman_run_n`` over the defined run values.
    """

    predictor: str
    protocol: str
    split_seeds: tuple[int | None, ...]
    model_seeds: tuple[int | None, ...]
    n_runs: int
    n_folds: int
    mae_mean: float
    mae_fold_std: float
    mae_fold_n: int
    mae_run_std: float
    spearman_kind: SpearmanKind
    spearman: float
    spearman_fold_std: float
    spearman_fold_n: int
    spearman_run_std: float
    spearman_run_n: int


@dataclass(frozen=True)
class MultiResult:
    """``folds``: fold rows of every run with ``split_seed`` and ``model_seed`` columns in front
    (``None`` where that seed does not apply); ``runs``: one :class:`Summary` row per run with the
    same two columns; ``summary``: :class:`MultiSummary`."""

    folds: pd.DataFrame
    runs: pd.DataFrame
    summary: MultiSummary


def evaluate_seeds(
    factory: PredictorFactory,
    ratings: pd.DataFrame,
    protocol: str,
    *,
    split_seeds: Sequence[int] = SPLIT_SEEDS,
    model_seeds: Sequence[int] | None = None,
    n_folds: int = 5,
) -> MultiResult:
    """Run :func:`evaluate` for every (split seed, model seed) combination.

    ``split_seeds`` is used only for ``respondent_grouped`` (other protocols are deterministic and
    run once per model seed). ``model_seeds=None`` means the predictor is deterministic and is
    built once with ``factory(None)``.
    """
    if protocol not in PROTOCOLS:
        raise ValueError(f"unknown protocol {protocol!r}; choose one of {PROTOCOLS}")
    splits: tuple[int | None, ...] = (
        tuple(split_seeds) if protocol == "respondent_grouped" else (None,)
    )
    models: tuple[int | None, ...] = (None,) if model_seeds is None else tuple(model_seeds)
    if not splits or not models:
        raise ValueError("need at least one split seed and one model seed")
    fold_frames, run_rows, name, kind = [], [], "", _SPEARMAN_KIND[protocol]
    for split_seed in splits:
        for model_seed in models:
            predictor = factory(model_seed)
            res = evaluate(predictor, ratings, protocol, n_folds=n_folds, seed=split_seed)
            name = res.summary.predictor
            frame = res.folds.copy()
            frame.insert(0, "model_seed", model_seed)
            frame.insert(0, "split_seed", split_seed)
            fold_frames.append(frame)
            run_rows.append({"split_seed": split_seed, "model_seed": model_seed,
                             **res.summary.__dict__})
    folds = pd.concat(fold_frames, ignore_index=True)
    runs = pd.DataFrame(run_rows)
    maes = folds["mae"].to_numpy(dtype=float)
    fold_maes = _seed_averaged(folds).to_numpy(dtype=float)
    run_rho = runs["spearman"].dropna().to_numpy(dtype=float)
    if kind == "per_fold":
        defined = folds["spearman"].dropna().to_numpy(dtype=float)
        rho = float(defined.mean()) if defined.size else float("nan")
        fold_std, fold_n = _std(defined), int(defined.size)
    else:
        rho = float(run_rho.mean()) if run_rho.size else float("nan")
        fold_std, fold_n = float("nan"), 0
    summary = MultiSummary(
        predictor=name,
        protocol=protocol,
        split_seeds=splits,
        model_seeds=models,
        n_runs=len(runs),
        n_folds=int(runs["n_folds"].iloc[0]),
        mae_mean=float(maes.mean()),
        mae_fold_std=_std(fold_maes),
        mae_fold_n=int(fold_maes.size),
        mae_run_std=_std(runs["mae_mean"].to_numpy(dtype=float)),
        spearman_kind=kind,
        spearman=rho,
        spearman_fold_std=fold_std,
        spearman_fold_n=fold_n,
        spearman_run_std=_std(run_rho),
        spearman_run_n=int(run_rho.size),
    )
    return MultiResult(folds, runs, summary)


def seed_averaged_fold_mae(result: MultiResult) -> pd.Series:
    """Fold MAE averaged over model seeds, keyed by ``(split_seed, fold)``.

    This is the unit for paired comparisons between predictors: two predictors evaluated with
    the same split seeds see exactly the same folds, so their values pair one to one.
    """
    return _seed_averaged(result.folds)


def _seed_averaged(folds: pd.DataFrame) -> pd.Series:
    keyed = folds.assign(split_seed=folds["split_seed"].astype(object))
    return keyed.groupby(["split_seed", "fold"], dropna=False, sort=True)["mae"].mean()


def paired_mae_difference(a: MultiResult, b: MultiResult) -> tuple[float, float, int]:
    """``(mean, std ddof=1, n)`` of the per-fold difference ``MAE(a) - MAE(b)``.

    Model-seed variation is averaged out first (:func:`seed_averaged_fold_mae`), so ``n`` is the
    number of distinct folds (8, 28 or 5 x number of split seeds), not folds x model seeds.
    Negative means ``a`` has the lower error. This is a description of the paired difference; no
    significance test is implied (folds share training data and are not independent).
    """
    if a.summary.protocol != b.summary.protocol or a.summary.split_seeds != b.summary.split_seeds:
        raise ValueError("paired difference needs the same protocol and split seeds")
    left, right = seed_averaged_fold_mae(a), seed_averaged_fold_mae(b)
    if not left.index.equals(right.index):
        raise ValueError("fold keys differ between the two results")
    diff = (left - right).to_numpy(dtype=float)
    return float(diff.mean()), _std(diff), int(diff.size)


@dataclass(frozen=True)
class PairedComparison:
    """Paired per-fold ``MAE(a) - MAE(b)`` (see :func:`paired_mae_difference`).

    ``wins`` = folds where ``a`` has strictly lower MAE, out of ``n``. ``seed_min`` /
    ``seed_max`` = smallest / largest mean difference over split seeds (one mean per split seed);
    NaN unless there are at least two split seeds.
    """

    mean: float
    std: float
    n: int
    wins: int
    seed_min: float
    seed_max: float


def paired_mae_comparison(a: MultiResult, b: MultiResult) -> PairedComparison:
    mean, std, n = paired_mae_difference(a, b)
    diff = seed_averaged_fold_mae(a) - seed_averaged_fold_mae(b)
    by_seed = diff.groupby(level="split_seed", dropna=False).mean()
    if len(by_seed) >= 2:
        seed_min, seed_max = float(by_seed.min()), float(by_seed.max())
    else:
        seed_min = seed_max = float("nan")
    return PairedComparison(mean, std, n, int((diff < 0).sum()), seed_min, seed_max)


# --- baselines -------------------------------------------------------------------------------


class GrandMean:
    """Predicts the mean of the training targets for every test pair (constant predictor)."""

    name = "grand_mean"
    constant = True

    def __call__(self, train: pd.Series, test_pairs: tuple[str, ...]) -> np.ndarray:
        return np.full(len(test_pairs), float(train.mean()))


class AthleteMean:
    """Additive athlete-effect model fitted on training targets only.

    ``y(i, j) = mu + e_i + e_j`` is fitted by least squares over the training pairs, with the
    identifiability constraint ``sum(e_i) = 0`` over the athletes that appear in training (rows
    appended to the least-squares system; ``np.linalg.lstsq`` returns the minimum-norm solution if
    the training graph still leaves the effects unidentified). An athlete absent from training
    gets ``e = 0``, i.e. it contributes nothing beyond ``mu``.

    In ``athlete_out`` this means: the held-out athlete is never seen, so a test pair
    ``(held-out, j)`` is predicted as ``mu + e_j`` -- the pairs are ranked purely by the
    *opponent's* estimated effect, and the held-out athlete's own appeal is not modelled at all.
    Because the 21 training pairs form a complete round robin of the other 7 athletes (a balanced
    design), ``mu`` equals the training grand mean exactly, so the baseline is "grand mean plus
    opponent effect". In ``pair_out`` (27 pairs, unbalanced) ``mu`` is close to but not exactly the
    training mean.
    """

    name = "athlete_mean"
    constant = False

    def __call__(self, train: pd.Series, test_pairs: tuple[str, ...]) -> np.ndarray:
        mu, effects = self.fit(train)
        out = []
        for pair in test_pairs:
            a, b = _pair_athletes(pair)
            out.append(mu + effects.get(a, 0.0) + effects.get(b, 0.0))
        return np.array(out, dtype=float)

    @staticmethod
    def fit(train: pd.Series) -> tuple[float, dict[str, float]]:
        """Return ``(mu, {athlete: effect})`` estimated from ``train`` (pair_id -> target)."""
        pairs = [_pair_athletes(p) for p in train.index]
        athletes = sorted({a for pair in pairs for a in pair}, key=_athlete_key)
        col = {a: k + 1 for k, a in enumerate(athletes)}
        x = np.zeros((len(pairs) + 1, len(athletes) + 1))
        y = np.zeros(len(pairs) + 1)
        for r, (a, b) in enumerate(pairs):
            x[r, 0] = 1.0
            x[r, col[a]] = 1.0
            x[r, col[b]] = 1.0
            y[r] = float(train.iloc[r])
        x[-1, 1:] = 1.0  # sum of effects = 0
        coef, *_ = np.linalg.lstsq(x, y, rcond=None)
        return float(coef[0]), {a: float(coef[col[a]]) for a in athletes}


class PairMean:
    """Predicts each test pair's own training target (its mean over the training respondents).

    Defined only when every test pair is also a training pair, i.e. in ``respondent_grouped``;
    in ``athlete_out`` / ``pair_out`` the test pair has no training target and this baseline does
    not apply (it raises rather than guessing). It is the obvious strongest baseline for the
    new-respondents question. Added after the first f1-04 results were seen, on a method-review
    finding; it changes no other number.
    """

    name = "pair_mean"
    constant = False

    def __call__(self, train: pd.Series, test_pairs: tuple[str, ...]) -> np.ndarray:
        missing = [p for p in test_pairs if p not in train.index]
        if missing:
            raise ValueError(f"pair_mean needs every test pair in training; missing {missing[:5]}")
        return train.reindex(list(test_pairs)).to_numpy(dtype=float)


BASELINES: tuple[Callable[[], Predictor], ...] = (GrandMean, AthleteMean)
PAIR_MEAN_PROTOCOLS: frozenset[str] = frozenset({"respondent_grouped"})


def baselines_for(protocol: str) -> tuple[Callable[[], Predictor], ...]:
    """Baselines that apply to ``protocol``: pair_mean only where test pairs are in training."""
    if protocol not in PROTOCOLS:
        raise ValueError(f"unknown protocol {protocol!r}; choose one of {PROTOCOLS}")
    extra = (PairMean,) if protocol in PAIR_MEAN_PROTOCOLS else ()
    return (*BASELINES, *extra)


SPREAD_NOTE = (
    "n = fold count; folds share training data and are not independent; "
    "do not derive SE / CI / p-values from these std"
)
PAIR_MEAN_NOTE = "pair_mean: n/a for athlete_out and pair_out (test pairs absent from training)"


# --- CLI -------------------------------------------------------------------------------------


def run_baselines(ratings: pd.DataFrame, *, n_folds: int, seed: int) -> pd.DataFrame:
    """Baselines under all three protocols; one summary row per (protocol, predictor)."""
    rows = []
    for protocol in PROTOCOLS:
        for make in baselines_for(protocol):
            s = evaluate(make(), ratings, protocol, n_folds=n_folds, seed=seed).summary
            rows.append(s.__dict__)
    return pd.DataFrame(rows)


def run_baselines_seeds(
    ratings: pd.DataFrame, *, n_folds: int, split_seeds: Sequence[int]
) -> pd.DataFrame:
    """Like :func:`run_baselines` but over several split seeds (one :class:`MultiSummary` row
    per (protocol, predictor)); seeds affect ``respondent_grouped`` only."""
    rows = []
    for protocol in PROTOCOLS:
        for make in baselines_for(protocol):
            res = evaluate_seeds(
                lambda _seed, make=make: make(),
                ratings,
                protocol,
                split_seeds=split_seeds,
                n_folds=n_folds,
            )
            rows.append(res.summary.__dict__)
    return pd.DataFrame(rows)


def main(argv: Sequence[str] | None = None) -> int:
    from kyokushinai.data import first_response_only, load_ratings

    parser = argparse.ArgumentParser(
        prog="python -m kyokushinai.eval",
        description="Evaluate the baselines under all protocols.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="run respondent_grouped with this single split seed only (default: seeds 0-4)",
    )
    parser.add_argument("--folds", type=int, default=5, help="K for respondent_grouped")
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help=f"split seeds for respondent_grouped (default: {' '.join(map(str, SPLIT_SEEDS))})",
    )
    parser.add_argument(
        "--first-response-only",
        action="store_true",
        help="sensitivity analysis: keep each respondent's first response only (plan K-5)",
    )
    args = parser.parse_args(argv)

    ratings = load_ratings()
    variant = "main (all responses)"
    if args.first_response_only:
        ratings = first_response_only(ratings)
        variant = "sensitivity (first response per respondent)"
    print(
        f"data: {variant}; {len(ratings)} ratings, {ratings['response_id'].nunique()} responses, "
        f"{ratings['respondent_id'].nunique()} respondents, {ratings['pair_id'].nunique()} pairs"
    )
    if args.seed is not None and args.seeds:
        parser.error("use either --seed or --seeds")
    if args.seed is not None:
        print(f"respondent_grouped: folds={args.folds}, single seed={args.seed}")
        table = run_baselines(ratings, n_folds=args.folds, seed=args.seed)
    else:
        seeds = list(args.seeds or SPLIT_SEEDS)
        print(f"respondent_grouped: folds={args.folds}, split seeds={seeds}")
        table = run_baselines_seeds(ratings, n_folds=args.folds, split_seeds=seeds)
    print(SPREAD_NOTE)
    print(PAIR_MEAN_NOTE)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(table.to_string(index=False, float_format=lambda v: f"{v:.6f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
