"""Tests for the SYNTHETIC instance generator (all data here is simulated)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from kyokushinai.objective import enumerate_brackets, is_feasible
from kyokushinai.synthetic import (
    SyntheticSpec,
    generate,
    main,
    synthetic_constraints,
    write_csv,
)

REAL = {f"A{i}" for i in range(1, 9)}


def _corr(inst) -> float:
    return float(np.corrcoef(inst.strength.to_numpy(), inst.effects.to_numpy())[0, 1])


def test_deterministic_and_distinct():
    a = generate(SyntheticSpec(n=16, seed=3))
    b = generate(SyntheticSpec(n=16, seed=3))
    assert a.enjoyment.equals(b.enjoyment)
    assert a.strength.equals(b.strength)
    assert a.effects.equals(b.effects)
    assert not a.enjoyment.equals(generate(SyntheticSpec(n=16, seed=4)).enjoyment)
    assert generate(SyntheticSpec(n=32, seed=3)).enjoyment.shape == (32, 32)


@pytest.mark.parametrize("n", [16, 32, 64])
def test_structure_and_problem(n):
    inst = generate(SyntheticSpec(n=n, seed=0))
    assert inst.label == f"synthetic-n{n}-seed0"
    assert inst.athletes[0] == "S01" and inst.athletes[-1] == f"S{n:02d}"
    assert not set(inst.athletes) & REAL
    e = inst.enjoyment.to_numpy()
    assert np.isnan(np.diag(e)).all()
    off = ~np.eye(n, dtype=bool)
    assert np.array_equal(e[off].reshape(-1), e.T[off].reshape(-1))
    assert e[off].min() >= 1.0 and e[off].max() <= 5.0
    problem = inst.problem()
    rng = np.random.default_rng(0)
    bracket = [inst.athletes[i] for i in rng.permutation(n)]
    assert math.isfinite(problem.score(bracket))


def test_strength_effect_correlation_close_to_rho():
    corrs = [_corr(generate(SyntheticSpec(n=64, seed=s))) for s in range(200)]
    assert abs(np.mean(corrs) - 0.7) < 0.05


def test_rho_zero_uncorrelated():
    corrs = [_corr(generate(SyntheticSpec(n=64, seed=s, rho=0.0))) for s in range(200)]
    assert abs(np.mean(corrs)) < 0.05


def test_rho_one_is_exact():
    inst = generate(SyntheticSpec(n=32, seed=1, rho=1.0))
    assert _corr(inst) == pytest.approx(1.0, abs=1e-9)


def test_noise_zero_is_additive():
    spec = SyntheticSpec(n=16, seed=2, mu=3.0, effect_sd=0.1, noise_sd=0.0)
    inst = generate(spec)
    assert inst.n_clipped == 0
    e = inst.enjoyment.to_numpy()
    eff = inst.effects.to_numpy()
    expected = 3.0 + eff[:, None] + eff[None, :]
    off = ~np.eye(16, dtype=bool)
    assert np.allclose(e[off], expected[off])


def test_effect_sd_zero_uses_independent_z():
    inst = generate(SyntheticSpec(n=64, seed=5, effect_sd=0.0, rho=1.0))
    assert (inst.effects == 0).all()
    # rho = 1 and z ~ N(0, 1): strength sd should be near strength_sd, and not constant.
    assert 0.3 < inst.strength.std() < 1.0
    again = generate(SyntheticSpec(n=64, seed=5, effect_sd=0.0, rho=1.0))
    assert inst.strength.equals(again.strength)
    assert math.isfinite(inst.problem().score(inst.athletes))


def test_pairs_table_and_csv(tmp_path):
    inst = generate(SyntheticSpec(n=16, seed=0))
    table = inst.pairs_table()
    assert len(table) == 16 * 15 // 2
    assert table["synthetic"].all()
    assert (table["label"] == inst.label).all()
    path = write_csv(inst, tmp_path / "out")
    assert path.name.startswith("synthetic") and path.name == "synthetic-n16-seed0-pairs.csv"
    assert path.exists()


def test_write_csv_refuses_data_dirs(tmp_path):
    inst = generate(SyntheticSpec(n=8, seed=0))
    for target in (tmp_path / "data", tmp_path / "data" / "anon"):
        with pytest.raises(ValueError):
            write_csv(inst, target)
        assert not target.exists()


def test_constraints_order_groups_and_feasibility():
    inst = generate(SyntheticSpec(n=16, seed=0))
    cons = synthetic_constraints(inst, n_seeds=4, n_groups=4)
    strengths = [inst.strength[a] for a in cons.seeds]
    assert strengths == sorted(strengths, reverse=True)
    top = set(inst.strength.sort_values(ascending=False).index[:4])
    assert set(cons.seeds) == top
    counts: dict[str, int] = {}
    for label in cons.groups.values():
        counts[label] = counts.get(label, 0) + 1
    assert max(counts.values()) <= 8 and set(counts) == {"G1", "G2", "G3", "G4"}
    assert cons.groups == synthetic_constraints(inst, 4, 4, 0).groups

    small = generate(SyntheticSpec(n=8, seed=0))
    c8 = synthetic_constraints(small)
    feasible = sum(is_feasible(b, c8) for b in enumerate_brackets(small.athletes))
    assert feasible > 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n": 12, "seed": 0},
        {"n": 1, "seed": 0},
        {"n": 0, "seed": 0},
        {"n": 16, "seed": -1},
        {"n": 16, "seed": 0, "effect_sd": -0.1},
        {"n": 16, "seed": 0, "noise_sd": -0.1},
        {"n": 16, "seed": 0, "strength_sd": -1.0},
        {"n": 16, "seed": 0, "rho": 1.5},
        {"n": 16, "seed": 0, "rho": -1.01},
    ],
)
def test_invalid_spec(kwargs):
    with pytest.raises(ValueError):
        generate(SyntheticSpec(**kwargs))


def test_invalid_constraint_args():
    inst = generate(SyntheticSpec(n=8, seed=0))
    with pytest.raises(ValueError):
        synthetic_constraints(inst, n_seeds=9)
    with pytest.raises(ValueError):
        synthetic_constraints(inst, n_groups=1)


def test_cli(tmp_path, capsys):
    assert main(["--n", "16", "--seed", "0", "--out", str(tmp_path / "o")]) == 0
    out = capsys.readouterr().out
    assert out.splitlines()[0].startswith("SYNTHETIC DATA")
    assert "synthetic-n16-seed0" in out
    assert (tmp_path / "o" / "synthetic-n16-seed0-pairs.csv").exists()


def test_different_n_are_independent_samples():
    small = generate(SyntheticSpec(n=16, seed=0))
    large = generate(SyntheticSpec(n=32, seed=0))
    assert not np.allclose(small.effects.to_numpy(), large.effects.to_numpy()[:16])
    assert small.effects.equals(generate(SyntheticSpec(n=16, seed=0)).effects)


def test_write_csv_refuses_data_case_insensitive(tmp_path):
    inst = generate(SyntheticSpec(n=8, seed=0))
    with pytest.raises(ValueError):
        write_csv(inst, tmp_path / "Data" / "anon")
    assert not (tmp_path / "Data").exists()


@pytest.mark.parametrize("bad", [1.0, True, "1", None])
def test_seed_type_checked(bad):
    with pytest.raises(ValueError):
        SyntheticSpec(n=8, seed=bad)
    with pytest.raises(ValueError):
        synthetic_constraints(generate(SyntheticSpec(n=8, seed=0)), seed=bad)
