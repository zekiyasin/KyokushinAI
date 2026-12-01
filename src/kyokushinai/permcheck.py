"""Permutation sanity check for the f1-04 feature models (ridge only).

This is a **sanity check, not a significance test**. It asks two questions about the ridge
results of ``kyokushinai.models`` in ``athlete_out`` and ``pair_out``:

Target permutation
    The pair labels (``pair_id``) are shuffled among the 28 pairs, so each pair mean is attached
    to a random pair; ``athlete_a`` / ``athlete_b`` are re-derived from the new label. Ridge
    ({all, overall}) and the two baselines (grand_mean, athlete_mean) are evaluated again. If the
    evaluation pipeline leaked the target, a model would still look good on shuffled labels.
    Reported per (predictor, feature set, protocol): observed MAE, mean and min of the permuted
    MAEs, and how many permutations reached an MAE <= the observed one.

Feature permutation
    The rows of ``features.athlete_table`` are shuffled among the 8 athletes (athlete X gets the
    side information of athlete Y) and ``pair_features`` is rebuilt; the targets stay. Ridge
    ({all, overall}) is evaluated again. Reported: distribution of permuted MAEs (mean, std, min,
    5th percentile, median, max), the number <= the observed MAE and the number below the
    athlete_mean baseline of that protocol.

Caveats
    * Only ridge is run: random forest and gradient boosting are too costly for hundreds of
      permutations. Nothing here speaks for them.
    * There are only 8! = 40320 athlete permutations, and with 22 columns over 8 athletes the
      ``all`` table is full rank, so it can act partly as an athlete identifier: a randomly
      assigned table can still encode "which athlete is this", which helps in ``pair_out`` where
      every athlete is seen in training. Some feature permutations beating athlete_mean in
      ``pair_out`` is therefore expected and does not by itself mean leakage.
    * ``respondent_grouped`` is not run (all pairs are on both sides; the check is about pairs).

Implementation
    In ``athlete_out`` and ``pair_out`` every respondent is on both sides, so a pair's target is its
    mean over all ratings. The ratings are therefore collapsed to one row per pair carrying that
    mean (:func:`collapse_to_pair_means`), which yields exactly the same targets and MAEs as the
    full table (tested) at a fraction of the cost. One ``np.random.default_rng(seed)`` stream
    draws the target permutations first, then the feature permutations; the run is deterministic.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence

import numpy as np
import pandas as pd

from kyokushinai import eval as ev
from kyokushinai.features import pair_features
from kyokushinai.models import FeatureModel, feature_columns

PROTOCOLS: tuple[str, ...] = ("athlete_out", "pair_out")
FEATURE_SETS: tuple[str, ...] = ("all", "overall")


def collapse_to_pair_means(ratings: pd.DataFrame) -> pd.DataFrame:
    """One row per pair whose ``rating`` is the pair's mean over all ratings.

    Valid only for protocols that use every respondent on both sides (athlete_out, pair_out).
    """
    means = ratings.groupby(["pair_id", "athlete_a", "athlete_b"], sort=True)["rating"].mean()
    out = means.reset_index()
    out.insert(0, "respondent_id", "ALL")
    out.insert(0, "response_id", 0)
    return out[["response_id", "respondent_id", "athlete_a", "athlete_b", "pair_id", "rating"]]


def permute_pair_labels(collapsed: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Shuffle pair labels among pairs; athlete columns follow the new label."""
    labels = collapsed["pair_id"].to_numpy()
    out = collapsed.copy()
    out["pair_id"] = labels[rng.permutation(labels.size)]
    split = out["pair_id"].str.split("-", expand=True)
    out["athlete_a"], out["athlete_b"] = split[0], split[1]
    return out


def permute_athletes(athletes: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Give every athlete the side-information row of a randomly chosen athlete."""
    out = athletes.iloc[rng.permutation(len(athletes))].copy()
    out.index = athletes.index
    return out


def _ridge(features: pd.DataFrame, feature_set: str) -> FeatureModel:
    return FeatureModel("ridge", features, feature_columns(feature_set), feature_set=feature_set)


def _mae(predictor, ratings: pd.DataFrame, protocol: str) -> float:
    return ev.evaluate(predictor, ratings, protocol).summary.mae_mean


def _summary(values: np.ndarray) -> dict[str, float]:
    return {
        "perm_mean": float(values.mean()),
        "perm_std": float(values.std(ddof=1)) if values.size >= 2 else float("nan"),
        "perm_min": float(values.min()),
        "perm_p5": float(np.percentile(values, 5)),
        "perm_median": float(np.median(values)),
        "perm_max": float(values.max()),
    }


def target_permutation(
    ratings: pd.DataFrame, features: pd.DataFrame, n_perms: int, rng: np.random.Generator
) -> pd.DataFrame:
    """Observed vs permuted-label MAE for ridge {all, overall} and the two baselines."""
    collapsed = collapse_to_pair_means(ratings)
    predictors = [("grand_mean", "-", ev.GrandMean()), ("athlete_mean", "-", ev.AthleteMean())]
    predictors += [("ridge", fs, _ridge(features, fs)) for fs in FEATURE_SETS]
    keys = [(name, fs, protocol) for name, fs, _ in predictors for protocol in PROTOCOLS]
    observed = {
        (name, fs, protocol): _mae(pred, collapsed, protocol)
        for name, fs, pred in predictors
        for protocol in PROTOCOLS
    }
    permuted: dict[tuple[str, str, str], list[float]] = {k: [] for k in keys}
    for _ in range(n_perms):
        shuffled = permute_pair_labels(collapsed, rng)
        for name, fs, pred in predictors:
            for protocol in PROTOCOLS:
                permuted[(name, fs, protocol)].append(_mae(pred, shuffled, protocol))
    rows = []
    for key in keys:
        values = np.array(permuted[key])
        obs = observed[key]
        summary = _summary(values)
        rows.append(
            {
                "protocol": key[2],
                "predictor": key[0],
                "feature_set": key[1],
                "observed": obs,
                "perm_mean": summary["perm_mean"],
                "perm_min": summary["perm_min"],
                "perm_le_observed": f"{int((values <= obs).sum())}/{values.size}",
            }
        )
    return pd.DataFrame(rows)


def feature_permutation(
    ratings: pd.DataFrame, athletes: pd.DataFrame, n_perms: int, rng: np.random.Generator
) -> pd.DataFrame:
    """Observed vs permuted-athlete-features MAE for ridge {all, overall}."""
    collapsed = collapse_to_pair_means(ratings)
    features = pair_features(athletes)
    baseline = {p: _mae(ev.AthleteMean(), collapsed, p) for p in PROTOCOLS}
    keys = [(fs, p) for fs in FEATURE_SETS for p in PROTOCOLS]
    observed = {(fs, p): _mae(_ridge(features, fs), collapsed, p) for fs, p in keys}
    permuted: dict[tuple[str, str], list[float]] = {k: [] for k in keys}
    for _ in range(n_perms):
        shuffled = pair_features(permute_athletes(athletes, rng))
        for fs, p in keys:
            permuted[(fs, p)].append(_mae(_ridge(shuffled, fs), collapsed, p))
    rows = []
    for fs, p in keys:
        values = np.array(permuted[(fs, p)])
        obs = observed[(fs, p)]
        rows.append(
            {
                "protocol": p,
                "predictor": "ridge",
                "feature_set": fs,
                "observed": obs,
                "athlete_mean": baseline[p],
                **_summary(values),
                "perm_le_observed": f"{int((values <= obs).sum())}/{values.size}",
                "perm_lt_athlete_mean": f"{int((values < baseline[p]).sum())}/{values.size}",
            }
        )
    return pd.DataFrame(rows)


def main(argv: Sequence[str] | None = None) -> int:
    from kyokushinai.data import load_attributes, load_ratings, load_results
    from kyokushinai.features import athlete_table

    parser = argparse.ArgumentParser(
        prog="python -m kyokushinai.permcheck",
        description="Permutation sanity check of the ridge models (not a significance test).",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--target-perms", type=int, default=200)
    parser.add_argument("--feature-perms", type=int, default=1000)
    args = parser.parse_args(argv)
    if args.target_perms < 1 or args.feature_perms < 1:
        parser.error("permutation counts must be >= 1")

    start = time.perf_counter()
    ratings = load_ratings()
    athletes = athlete_table(load_attributes(), load_results())
    rng = np.random.default_rng(args.seed)
    print(
        f"data: main (all responses); {len(ratings)} ratings, "
        f"{ratings['pair_id'].nunique()} pairs; seed={args.seed}, "
        f"target perms={args.target_perms}, feature perms={args.feature_perms}"
    )
    print("sanity check, not a significance test; ridge only (random forest / gradient boosting")
    print("not run); protocols athlete_out and pair_out; MAE = mean over folds")
    fmt = {"float_format": lambda v: f"{v:.6f}", "index": False}
    with pd.option_context("display.width", 250, "display.max_columns", None):
        print("\n== target permutation: pair labels shuffled among the 28 pairs")
        print(target_permutation(ratings, pair_features(athletes), args.target_perms, rng)
              .to_string(**fmt))
        print("\n== feature permutation: athlete_table rows shuffled among the 8 athletes")
        print("   note: 8! = 40320 permutations only; the 22-column 'all' table is full rank and")
        print("   can act partly as an athlete identifier, which helps in pair_out")
        print(feature_permutation(ratings, athletes, args.feature_perms, rng).to_string(**fmt))
    print(f"elapsed: {time.perf_counter() - start:.1f} s", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
