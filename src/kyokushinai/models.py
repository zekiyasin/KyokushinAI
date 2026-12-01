"""Feature-based pair models evaluated with the f1-01 protocol (plan item f1-04).

Models
    Three scikit-learn regressors wrapped as :data:`kyokushinai.eval.Predictor` adapters
    (:class:`FeatureModel`). Each adapter closes over a pair_id -> feature table built by
    :func:`build_features` from ``attributes.csv`` and ``results.csv`` only; no survey rating and
    nothing derived from it enters a feature. The adapter sees the training targets of one fold
    and the test pair ids, never the test targets (enforced by ``eval.evaluate_fold``).

    Every hyperparameter below was fixed before any model result was seen and is not tuned on
    test folds (AGENTS §5 #7). The training sets are tiny (21 pairs in ``athlete_out``, 27 in
    ``pair_out``, 28 noisy pair means in ``respondent_grouped``), so the settings favour strong
    regularisation and low variance over flexibility.

    ``ridge``
        ``StandardScaler`` -> ``RidgeCV``. The scaler is fitted on the training fold only.
        ``alpha`` is chosen inside the training fold by RidgeCV's efficient leave-one-out
        (squared error) over the fixed grid :data:`RIDGE_ALPHAS` (1e-3 .. 1e3, 13 log steps).
        LOO is deterministic and needs no inner split order; the training-fold scaler being fitted
        before the inner LOO only affects alpha selection inside the training fold, never the test
        fold. Constant columns (possible in a fold, e.g. ``best_rank_*`` with two values overall)
        get scale 1 from StandardScaler and a zero coefficient; they do not raise.
    ``random_forest``
        200 trees, ``min_samples_leaf=3`` (no leaf fits a single noisy mean), ``max_features=0.5``
        (decorrelates trees; with the 2-column ``overall`` set this is one column per split),
        bootstrap on. Random: run with model seeds 0..4.
    ``gradient_boosting``
        100 stages, ``learning_rate=0.05``, ``max_depth=2``, ``min_samples_leaf=3``,
        ``subsample=0.8``; squared-error loss. Shallow, slow and subsampled for the same reason.
        Random (subsampling): model seeds 0..4.

Feature sets (pre-registered; both are reported, none is selected afterwards)
    ``all`` -- the 22 columns of ``features.pair_features``; ``overall`` -- the 2 columns
    ``overall_absdiff`` and ``overall_sum``.

How to read the protocols for these models
    ``athlete_out`` is the "new athlete" question. The athlete-mean baseline cannot model the
    held-out athlete at all (its effect is 0, so it ranks the 7 test pairs only by the opponent),
    whereas a feature model does see the held-out athlete's attributes and results. This is the
    one protocol where side information can add something the baseline structurally lacks.
    In ``pair_out`` the athlete-mean baseline has seen both athletes in 6 other pairs each, which
    is a strong position for it; ``respondent_grouped`` asks about new raters on the same pairs,
    where a baseline that memorises pair structure is expected to be hard to beat.

Comparison with baselines
    Baselines run on exactly the same folds. The paired difference ``MAE(model) - MAE(baseline)``
    is computed per fold after averaging the model over its model seeds
    (``eval.paired_mae_difference``) and reported as mean, std (ddof=1) and n. Negative means the
    model has the lower error. No significance claim is made.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from kyokushinai import eval as ev
from kyokushinai.features import FEATURE_GROUPS, athlete_table, pair_features

MODEL_KINDS: tuple[str, ...] = ("ridge", "random_forest", "gradient_boosting")
RANDOM_KINDS: frozenset[str] = frozenset({"random_forest", "gradient_boosting"})
MODEL_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
RIDGE_ALPHAS: tuple[float, ...] = tuple(float(a) for a in np.logspace(-3, 3, 13))
RF_PARAMS: dict[str, Any] = {
    "n_estimators": 200,
    "min_samples_leaf": 3,
    "max_features": 0.5,
    "bootstrap": True,
    "n_jobs": 1,
}
GB_PARAMS: dict[str, Any] = {
    "n_estimators": 100,
    "learning_rate": 0.05,
    "max_depth": 2,
    "min_samples_leaf": 3,
    "subsample": 0.8,
}
FEATURE_SETS: tuple[str, ...] = ("all", "overall")
_FORBIDDEN_FRAGMENTS = ("rating", "target", "enjoy", "y_true", "y_pred")


def build_features() -> pd.DataFrame:
    """All 22 symmetric pair features for the 28 real pairs, from attributes and results only."""
    from kyokushinai.data import load_attributes, load_results

    return pair_features(athlete_table(load_attributes(), load_results()))


def feature_columns(feature_set: str) -> tuple[str, ...]:
    if feature_set == "all":
        return tuple(c for group in FEATURE_GROUPS.values() for c in group)
    if feature_set == "overall":
        return FEATURE_GROUPS["overall"]
    raise ValueError(f"unknown feature set {feature_set!r}; choose one of {FEATURE_SETS}")


def check_feature_table(features: pd.DataFrame) -> None:
    """Refuse tables whose column names suggest a survey rating or a target."""
    bad = [c for c in features.columns if any(f in c.lower() for f in _FORBIDDEN_FRAGMENTS)]
    if bad:
        raise ValueError(f"feature table contains target-like columns: {bad}")
    if not np.all(np.isfinite(features.to_numpy(dtype=float))):
        raise ValueError("feature table must be finite")


def make_estimator(kind: str, seed: int | None):
    """A fresh unfitted estimator with the fixed hyperparameters of ``kind``."""
    if kind == "ridge":
        return make_pipeline(StandardScaler(), RidgeCV(alphas=RIDGE_ALPHAS))
    if kind not in RANDOM_KINDS:
        raise ValueError(f"unknown model {kind!r}; choose one of {MODEL_KINDS}")
    if seed is None:
        raise ValueError(f"{kind} is random: pass a model seed")
    if kind == "random_forest":
        return RandomForestRegressor(random_state=seed, **RF_PARAMS)
    return GradientBoostingRegressor(random_state=seed, **GB_PARAMS)


class FeatureModel:
    """``eval.Predictor`` adapter: fit ``kind`` on the training pairs' features, predict tests.

    ``features`` is a pair_id-indexed table; only ``columns`` are used. A fresh estimator is
    built for every call, so folds share nothing. ``last_estimator_`` keeps the estimator of the
    most recent call (inspection and tests only).
    """

    constant = False

    def __init__(
        self,
        kind: str,
        features: pd.DataFrame,
        columns: Sequence[str],
        seed: int | None = None,
        feature_set: str = "custom",
    ) -> None:
        check_feature_table(features)
        missing = [c for c in columns if c not in features.columns]
        if missing:
            raise ValueError(f"feature columns not in table: {missing}")
        make_estimator(kind, seed)  # validate kind / seed early
        self.kind = kind
        self.seed = seed
        self.feature_set = feature_set
        self.columns = tuple(columns)
        self._features = features.loc[:, list(self.columns)].astype(float).copy()
        self.name = kind
        self.last_estimator_: Any = None

    def _rows(self, pairs: Sequence[str]) -> np.ndarray:
        unknown = [p for p in pairs if p not in self._features.index]
        if unknown:
            raise ValueError(f"no features for pairs {unknown[:5]}")
        return self._features.loc[list(pairs)].to_numpy()

    def __call__(self, train: pd.Series, test_pairs: tuple[str, ...]) -> np.ndarray:
        estimator = make_estimator(self.kind, self.seed)
        estimator.fit(self._rows(list(train.index)), train.to_numpy(dtype=float))
        self.last_estimator_ = estimator
        return np.asarray(estimator.predict(self._rows(test_pairs)), dtype=float)


def chosen_alpha(estimator: Pipeline) -> float:
    return float(estimator[-1].alpha_)


def model_factory(kind: str, features: pd.DataFrame, feature_set: str) -> ev.PredictorFactory:
    columns = feature_columns(feature_set)

    def factory(seed: int | None) -> FeatureModel:
        return FeatureModel(kind, features, columns, seed=seed, feature_set=feature_set)

    return factory


# --- full comparison -------------------------------------------------------------------------

PROTOCOL_QUESTION: dict[str, str] = {
    "athlete_out": "new athlete (athlete_mean cannot model the held-out athlete)",
    "pair_out": "new pair of known athletes (athlete_mean saw both in 6 pairs each)",
    "respondent_grouped": "new respondents, same pairs",
}
PROTOCOL_NOTE: dict[str, str] = {
    "athlete_out": "spearman is per fold over 7 test pairs",
    "pair_out": (
        "spearman is pooled leave-one-out; biased downward for predictors that shrink to the "
        "training mean; differences in it are not interpreted"
    ),
    "respondent_grouped": "spearman is per fold over 28 pairs; pair_mean applies here only",
}
BASELINE_NAMES: tuple[str, ...] = ("athlete_mean", "grand_mean", "pair_mean")
METRIC_COLUMNS: tuple[str, ...] = (
    "predictor", "feature_set", "n_runs", "n_folds", "mae_mean", "mae_fold_std", "mae_fold_n",
    "mae_run_std", "spearman_kind", "spearman", "spearman_fold_std", "spearman_fold_n",
    "spearman_run_std", "spearman_run_n",
)


def _diff_columns(base: str) -> tuple[str, ...]:
    return tuple(
        f"d_{base}{suffix}" for suffix in ("", "_std", "_n", "_wins", "_seed_min", "_seed_max")
    )


def run_all(
    ratings: pd.DataFrame,
    features: pd.DataFrame,
    *,
    kinds: Sequence[str] = MODEL_KINDS,
    feature_sets: Sequence[str] = FEATURE_SETS,
    split_seeds: Sequence[int] = ev.SPLIT_SEEDS,
    model_seeds: Sequence[int] = MODEL_SEEDS,
    n_folds: int = 5,
    protocols: Sequence[str] = ev.PROTOCOLS,
) -> pd.DataFrame:
    """Models and the applicable baselines on identical folds; one row per (protocol, predictor,
    feature set).

    Columns: protocol, :data:`METRIC_COLUMNS`, and for each baseline ``b`` in
    :data:`BASELINE_NAMES`: ``d_<b>`` (mean paired per-fold MAE difference, row minus baseline;
    negative = row better), ``d_<b>_std`` (ddof=1), ``d_<b>_n`` (folds), ``d_<b>_wins`` (string
    ``"k/n"``: folds where the row has strictly lower MAE), ``d_<b>_seed_min`` / ``_seed_max``
    (min / max over split seeds of the per-seed mean difference; NaN with one split seed).
    ``pair_mean`` applies only to ``respondent_grouped`` (:func:`eval.baselines_for`); elsewhere
    it has no row and its ``d_pair_mean*`` columns are NaN / ``"n/a"``. ``pair_mean`` was added
    after the first f1-04 results, on a method-review finding; it changes no other number.
    """
    rows = []
    for protocol in protocols:
        common = {"split_seeds": split_seeds, "n_folds": n_folds}
        baselines: dict[str, ev.MultiResult] = {}
        for make in ev.baselines_for(protocol):
            res = ev.evaluate_seeds(lambda _s, make=make: make(), ratings, protocol, **common)
            baselines[res.summary.predictor] = res
        entries: list[tuple[str, ev.MultiResult]] = [("-", r) for r in baselines.values()]
        for kind in kinds:
            for feature_set in feature_sets:
                seeds = model_seeds if kind in RANDOM_KINDS else None
                res = ev.evaluate_seeds(
                    model_factory(kind, features, feature_set),
                    ratings,
                    protocol,
                    model_seeds=seeds,
                    **common,
                )
                entries.append((feature_set, res))
        for feature_set, res in entries:
            s = res.summary
            row: dict[str, Any] = {"protocol": protocol}
            for column in METRIC_COLUMNS:
                row[column] = feature_set if column == "feature_set" else getattr(s, column)
            for base_name in BASELINE_NAMES:
                d, d_std, d_n, d_wins, d_min, d_max = _diff_columns(base_name)
                base = baselines.get(base_name)
                if base is None:
                    row.update({d: np.nan, d_std: np.nan, d_n: np.nan, d_wins: "n/a",
                                d_min: np.nan, d_max: np.nan})
                    continue
                c = ev.paired_mae_comparison(res, base)
                row.update({d: c.mean, d_std: c.std, d_n: c.n, d_wins: f"{c.wins}/{c.n}",
                            d_min: c.seed_min, d_max: c.seed_max})
            rows.append(row)
    table = pd.DataFrame(rows)
    for base_name in BASELINE_NAMES:
        column = f"d_{base_name}_n"
        table[column] = table[column].astype("Int64")  # integer count, <NA> where n/a
    return table


def main(argv: Sequence[str] | None = None) -> int:
    from kyokushinai.data import first_response_only, load_ratings

    parser = argparse.ArgumentParser(
        prog="python -m kyokushinai.models",
        description="Ridge / random forest / gradient boosting vs. baselines, all protocols.",
    )
    parser.add_argument(
        "--first-response-only",
        action="store_true",
        help="sensitivity analysis: keep each respondent's first response only (plan K-5)",
    )
    args = parser.parse_args(argv)

    start = time.perf_counter()
    ratings = load_ratings()
    variant = "main (all responses)"
    if args.first_response_only:
        ratings = first_response_only(ratings)
        variant = "sensitivity (first response per respondent)"
    features = build_features()
    print(
        f"data: {variant}; {len(ratings)} ratings, {ratings['response_id'].nunique()} responses, "
        f"{ratings['respondent_id'].nunique()} respondents, {ratings['pair_id'].nunique()} pairs"
    )
    print(
        f"split seeds (respondent_grouped, 5 folds): {list(ev.SPLIT_SEEDS)}; "
        f"model seeds (random_forest, gradient_boosting): {list(MODEL_SEEDS)}"
    )
    print(ev.SPREAD_NOTE)
    print(
        "mae_fold_std / mae_fold_n: over fold MAEs averaged over model seeds; "
        "mae_run_std: over runs (split seed x model seed)"
    )
    print(
        "d_<baseline> = paired per-fold MAE(row) - MAE(baseline), model seeds averaged per fold; "
        "negative = row better; wins = folds with strictly lower MAE"
    )
    print(ev.PAIR_MEAN_NOTE)
    table = run_all(ratings, features)
    fmt = {"float_format": lambda v: f"{v:.6f}", "index": False, "na_rep": "n/a"}
    with pd.option_context("display.width", 250, "display.max_columns", None):
        for protocol in ev.PROTOCOLS:
            print(f"\n== {protocol}: {PROTOCOL_QUESTION[protocol]}")
            print(f"   note: {PROTOCOL_NOTE[protocol]}")
            part = table[table["protocol"] == protocol]
            print(part[list(METRIC_COLUMNS)].to_string(**fmt))
            for base_name in BASELINE_NAMES:
                if base_name == "pair_mean" and protocol not in ev.PAIR_MEAN_PROTOCOLS:
                    continue
                columns = ["predictor", "feature_set", *_diff_columns(base_name)]
                if protocol != "respondent_grouped":
                    columns = columns[:-2]  # seed min / max need several split seeds
                print(f"-- paired difference to {base_name}")
                print(part[columns].to_string(**fmt))
    # timing goes to stderr so stdout stays byte-identical across runs
    print(f"elapsed: {time.perf_counter() - start:.1f} s", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
