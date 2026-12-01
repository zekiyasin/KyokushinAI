"""SYNTHETIC tournament problems (N = 16 / 32 / 64 ...) for testing search algorithms.

THIS IS SIMULATED DATA, NOT MEASUREMENT. The real project has 8 athletes, where all 315 brackets
can be searched exhaustively. Search methods (local search, RL) only become meaningful at
``N >= 16``, so this module generates artificial athletes and pair enjoyment values. Every
parameter below is an explicit ASSUMPTION; nothing here is calibrated to, fitted on, or claimed
to resemble the real survey data. Results obtained on synthetic instances must never be reported
as results on the real athletes (AGENTS.md section 5 #5). Everything carries a ``synthetic``
label: instance label, file name and a ``synthetic`` column.

Generative model (one ``np.random.default_rng([n, seed])`` chain, so different N are
independent samples, not prefixes of each other; draw order: effects, pair noise,
then the strength noise)::

    e_i   ~ N(0, effect_sd)                         athlete effect (how attractive i is to watch)
    eps_ij ~ N(0, noise_sd)                         pair-specific noise, drawn once per i < j
    E_ij  = clip(mu + e_i + e_j + eps_ij, 1, 5)     symmetric; the 1-5 survey scale
    z_i   = e_i / effect_sd                         (effect_sd == 0: z_i ~ N(0, 1), independent)
    s_i   = strength_mean + strength_sd * (rho * z_i + sqrt(1 - rho**2) * u_i),  u_i ~ N(0, 1)

so strength and attractiveness are correlated with coefficient ``rho`` (before clipping, which
does not touch strength). Win probabilities are then ``win_matrix(strength, k)``, the same
assumed logistic form as for the real athletes.

Athlete ids are ``S01``, ``S02``, ... and never collide with the real pseudonyms A1-A8.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from kyokushinai.objective import Constraints, Problem, make_problem
from kyokushinai.winprob import K_MAIN, win_matrix

SYNTHETIC_WARNING = "SYNTHETIC DATA - simulated under stated assumptions, not real measurements"


@dataclass(frozen=True)
class SyntheticSpec:
    """Parameters of one synthetic instance (all defaults are assumptions, not fitted values)."""

    n: int
    seed: int
    mu: float = 3.5
    effect_sd: float = 0.4
    noise_sd: float = 0.25
    strength_mean: float = 3.5
    strength_sd: float = 0.6
    rho: float = 0.7

    def __post_init__(self) -> None:
        n = self.n
        if not isinstance(n, int | np.integer) or isinstance(n, bool) or n < 2 or n & (n - 1):
            raise ValueError(f"n must be a power of two >= 2, got {n!r}")
        if not isinstance(self.seed, int | np.integer) or isinstance(self.seed, bool):
            raise ValueError(f"seed must be an int, got {self.seed!r}")
        if self.seed < 0:
            raise ValueError(f"seed must be >= 0, got {self.seed}")
        for name in ("mu", "effect_sd", "noise_sd", "strength_mean", "strength_sd", "rho"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite, got {getattr(self, name)!r}")
        for name in ("effect_sd", "noise_sd", "strength_sd"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0, got {getattr(self, name)}")
        if abs(self.rho) > 1:
            raise ValueError(f"|rho| must be <= 1, got {self.rho}")


@dataclass(frozen=True, eq=False)
class SyntheticInstance:
    """A generated instance. ``enjoyment`` is symmetric with a NaN diagonal; ``strength`` and
    ``effects`` are Series indexed by athlete id. ``label`` always starts with ``synthetic``."""

    spec: SyntheticSpec
    athletes: tuple[str, ...]
    enjoyment: pd.DataFrame
    strength: pd.Series
    effects: pd.Series
    label: str

    @property
    def n_clipped(self) -> int:
        """Number of athlete pairs whose enjoyment hit the 1 or 5 bound."""
        values = self.enjoyment.to_numpy()
        upper = values[np.triu_indices(len(self.athletes), 1)]
        return int(((upper <= 1.0) | (upper >= 5.0)).sum())

    def problem(
        self, k: float = K_MAIN, round_weights: Sequence[float] | None = None
    ) -> Problem:
        """The bracket objective on this instance (win matrix from ``strength`` with ``k``)."""
        return make_problem(self.enjoyment, win_matrix(self.strength, k), round_weights)

    def pairs_table(self) -> pd.DataFrame:
        """One row per athlete pair, every row flagged ``synthetic=True`` and labelled."""
        rows = [
            (a, b, f"{a}-{b}", float(self.enjoyment.loc[a, b]))
            for i, a in enumerate(self.athletes)
            for b in self.athletes[i + 1 :]
        ]
        table = pd.DataFrame(
            rows, columns=["athlete_a", "athlete_b", "pair_id", "enjoyment"]
        )
        table["synthetic"] = True
        table["label"] = self.label
        return table


def _athlete_ids(n: int) -> tuple[str, ...]:
    width = max(2, len(str(n)))
    return tuple(f"S{i:0{width}d}" for i in range(1, n + 1))


def generate(spec: SyntheticSpec) -> SyntheticInstance:
    """Generate the instance for ``spec``; same spec gives the identical instance."""
    n = int(spec.n)
    rng = np.random.default_rng([n, int(spec.seed)])
    effects = rng.normal(0.0, spec.effect_sd, size=n)
    rows, cols = np.triu_indices(n, 1)
    eps = rng.normal(0.0, spec.noise_sd, size=rows.size)
    if spec.effect_sd > 0:
        z = effects / spec.effect_sd
    else:  # z undefined: draw it independently so rho still means "correlation with z"
        z = rng.normal(0.0, 1.0, size=n)
    u = rng.normal(0.0, 1.0, size=n)
    strength = spec.strength_mean + spec.strength_sd * (
        spec.rho * z + math.sqrt(max(0.0, 1.0 - spec.rho**2)) * u
    )

    values = np.clip(spec.mu + effects[rows] + effects[cols] + eps, 1.0, 5.0)
    matrix = np.full((n, n), np.nan)
    matrix[rows, cols] = values
    matrix[cols, rows] = values

    ids = _athlete_ids(n)
    index = pd.Index(ids, name="athlete_id")
    return SyntheticInstance(
        spec=spec,
        athletes=ids,
        enjoyment=pd.DataFrame(matrix, index=index, columns=index.copy()),
        strength=pd.Series(strength, index=index, name="strength"),
        effects=pd.Series(effects, index=index, name="effect"),
        label=f"synthetic-n{n}-seed{spec.seed}",
    )


def synthetic_constraints(
    instance: SyntheticInstance, n_seeds: int = 4, n_groups: int = 4, seed: int = 0
) -> Constraints:
    """Synthetic seeding and group labels for the feasibility mechanism.

    Seeds are the ``n_seeds`` strongest athletes (strongest first). Groups ``"G1".."Gk"`` are a
    seeded random, balanced assignment (at most ``ceil(N / n_groups) <= N / 2`` members each, so
    separation stays possible; hence ``n_groups >= 2``).
    """
    n = len(instance.athletes)
    if not 0 <= n_seeds <= n:
        raise ValueError(f"n_seeds must be in [0, {n}], got {n_seeds}")
    if not 2 <= n_groups <= n:
        raise ValueError(f"n_groups must be in [2, {n}], got {n_groups}")
    if not isinstance(seed, int | np.integer) or isinstance(seed, bool) or seed < 0:
        raise ValueError(f"seed must be an int >= 0, got {seed!r}")
    ranked = instance.strength.sort_values(ascending=False, kind="stable")
    seeds = tuple(ranked.index[:n_seeds])
    # labelled stream: never coincides with the instance stream [n, seed]
    rng = np.random.default_rng([9009, n, instance.spec.seed, int(seed)])
    order = rng.permutation(n)
    groups = {instance.athletes[j]: f"G{i % n_groups + 1}" for i, j in enumerate(order)}
    return Constraints(seeds=seeds, groups=groups)


def write_csv(instance: SyntheticInstance, directory: Path) -> Path:
    """Write ``pairs_table()`` to ``<directory>/<label>-pairs.csv``; refuses ``data/`` paths."""
    target = Path(directory).resolve()
    if any(part.lower() == "data" for part in target.parts):
        raise ValueError(f"refusing to write synthetic data under a 'data' directory: {target}")
    target.mkdir(parents=True, exist_ok=True)
    path = target / f"{instance.label}-pairs.csv"
    instance.pairs_table().to_csv(path, index=False)
    return path


def summary(instance: SyntheticInstance) -> str:
    """Printable summary; the first line is the synthetic-data warning."""
    values = instance.enjoyment.to_numpy()
    upper = values[np.triu_indices(len(instance.athletes), 1)]
    effects = instance.effects.to_numpy()
    strength = instance.strength.to_numpy()
    if effects.std() > 0 and strength.std() > 0 and len(effects) > 1:
        corr = f"{np.corrcoef(strength, effects)[0, 1]:.3f}"
    else:
        corr = "undefined (zero variance)"
    return "\n".join(
        [
            SYNTHETIC_WARNING,
            f"label: {instance.label}",
            f"N: {len(instance.athletes)} ({upper.size} pairs)",
            f"enjoyment min/mean/max: {upper.min():.3f} / {upper.mean():.3f} / {upper.max():.3f}",
            f"clipped cells (pairs at 1 or 5): {instance.n_clipped}",
            f"strength-effect correlation (sample): {corr}",
        ]
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate a SYNTHETIC tournament instance.")
    parser.add_argument("--n", type=int, required=True, help="athletes (power of two)")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, default=None, help="directory for the pairs CSV")
    args = parser.parse_args(argv)
    instance = generate(SyntheticSpec(n=args.n, seed=args.seed))
    print(summary(instance))
    if args.out is not None:
        print(f"wrote {write_csv(instance, args.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
