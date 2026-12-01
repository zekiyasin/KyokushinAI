"""Tests for kyokushinai.recommend (fixture scoring and recommendation with byes)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from kyokushinai.data import (
    ANON_DIR,
    ATHLETES,
    ATTRIBUTE_COLUMNS,
    load_attributes,
    load_results,
    pair_id,
)
from kyokushinai.exhaustive import exhaustive_search, format_bracket, summarize
from kyokushinai.features import athlete_table, pair_features
from kyokushinai.models import feature_columns
from kyokushinai.objective import Constraints, canonical, is_feasible, real_problem
from kyokushinai.recommend import (
    MODEL_NOTES,
    PROXY_WARNING,
    WIN_WARNING,
    _symmetric_pair_matrix_columns,
    build_problem_from_participants,
    extract_constraints_from_participants,
    main,
    parse_bracket,
    recommend_fixture,
    score_fixture,
)
from kyokushinai.winprob import K_VALUES

REAL = pytest.mark.skipif(not ANON_DIR.exists(), reason="data/anon not generated yet")


def _synthetic_participants(
    ids: tuple[str, ...],
    *,
    mode: str = "all",
    seed: int = 0,
    with_constraints: bool = False,
) -> pd.DataFrame:
    """Create a purely synthetic participants DataFrame (never real people)."""
    rng = np.random.default_rng(seed)
    rows = []
    for i, aid in enumerate(ids):
        row: dict[str, object] = {"athlete_id": aid}
        attrs = rng.uniform(1.5, 4.8, size=len(ATTRIBUTE_COLUMNS))
        if mode in ("all", "attrs"):
            for col, val in zip(ATTRIBUTE_COLUMNS, attrs, strict=True):
                row[col] = round(float(val), 3)
        elif mode == "overall":
            row["overall"] = round(float(attrs.mean()), 3)
        else:
            raise ValueError(mode)
        if mode == "all":
            best_rank = int(rng.integers(1, 5))
            row["weight_kg"] = round(float(rng.uniform(62.0, 92.0)), 1)
            row["best_rank"] = best_rank
            row["mean_rank"] = round(float(best_rank + rng.uniform(0.0, 2.0)), 2)
            row["n_results"] = int(rng.integers(1, 6))
        if with_constraints:
            row["seed"] = i + 1 if i < min(4, len(ids)) else np.nan
            row["group"] = f"G{(i % 3) + 1}"
        rows.append(row)
    return pd.DataFrame(rows)


@REAL
def test_symmetric_feature_parity_with_features_module():
    table = athlete_table(load_attributes(), load_results())
    expected = pair_features(table)
    for fset in ("all", "overall"):
        cols = feature_columns(fset)
        pairs, mat = _symmetric_pair_matrix_columns(table, ATHLETES, cols)
        pair_ids = [pair_id(a, b) for a, b in pairs]
        np.testing.assert_allclose(mat, expected.loc[pair_ids, list(cols)].to_numpy(), atol=1e-12)


@REAL
def test_automatic_model_selection_and_strict_validation():
    ids = ("N1", "N2", "N3", "N4")
    p_all = build_problem_from_participants(_synthetic_participants(ids, mode="all", seed=1))
    assert p_all.source == "ridge/all"
    assert MODEL_NOTES["ridge/all"] in p_all.warnings

    p_attrs = build_problem_from_participants(_synthetic_participants(ids, mode="attrs", seed=1))
    assert p_attrs.source == "ridge/overall"
    assert MODEL_NOTES["ridge/overall"] in p_attrs.warnings

    p_ov = build_problem_from_participants(_synthetic_participants(ids, mode="overall", seed=1))
    assert p_ov.source == "ridge/overall"

    # Partial extra columns or partial attributes or NaNs must raise (no silent imputation).
    df_partial_extra = _synthetic_participants(ids, mode="attrs", seed=2).assign(weight_kg=75.0)
    with pytest.raises(ValueError, match="no silent imputation"):
        build_problem_from_participants(df_partial_extra)

    df_partial_attrs = _synthetic_participants(ids, mode="attrs", seed=2).drop(columns=["power"])
    with pytest.raises(ValueError, match="no silent imputation"):
        build_problem_from_participants(df_partial_attrs)

    df_nan = _synthetic_participants(ids, mode="overall", seed=2)
    df_nan.loc[1, "overall"] = np.nan
    with pytest.raises(ValueError, match="missing or non-finite"):
        build_problem_from_participants(df_nan)

    df_mismatch = _synthetic_participants(ids, mode="attrs", seed=2)
    df_mismatch["overall"] = 1.0
    with pytest.raises(ValueError, match="disagrees"):
        build_problem_from_participants(df_mismatch)


@REAL
def test_arbitrary_ids_row_order_invariance_and_seed_byes():
    ids = ("P_alpha", "P_beta", "K10", "K2", "Z9", "M3")
    df = _synthetic_participants(ids, mode="all", seed=5)
    df_shuffled = df.sample(frac=1.0, random_state=9).reset_index(drop=True)

    cons = Constraints(seeds=("P_alpha", "K2"))
    rec_a = recommend_fixture(participants=df, constraints=cons)
    rec_b = recommend_fixture(participants=df_shuffled, constraints=cons)
    assert rec_a.bracket == rec_b.bracket
    assert rec_a.score == pytest.approx(rec_b.score, abs=1e-12)
    assert rec_a.n_athletes == 6 and rec_a.n_byes == 2 and rec_a.n_matches == 5
    assert is_feasible(rec_a.bracket, cons)

    # All predicted off-diagonal enjoyment values are clipped within [1, 5].
    prep = build_problem_from_participants(df)
    off = ~np.eye(len(ids), dtype=bool)
    e = prep.problem.enjoyment[off]
    assert ((e >= 1.0) & (e <= 5.0)).all()


@REAL
def test_known_athletes_full_and_bye_subset():
    rec = recommend_fixture()
    exact = summarize(exhaustive_search(real_problem()))
    assert rec.source == "survey_mean"
    assert rec.exact is True and rec.solver == "exhaustive"
    assert rec.bracket == exact["best_bracket"]
    assert rec.score == pytest.approx(exact["best_score"], abs=1e-12)
    assert PROXY_WARNING in rec.warnings and WIN_WARNING in rec.warnings
    assert list(rec.k_sensitivity["k"]) == list(K_VALUES)

    scored = score_fixture(rec.bracket)
    assert scored.rank == 1
    assert scored.score == pytest.approx(rec.score, abs=1e-12)
    assert scored.percentile_above_or_equal == pytest.approx(100.0)
    assert scored.violations == ()

    # Real subset N=6 with 2 byes uses survey_mean directly.
    sub_rec = recommend_fixture(athletes=("A1", "A2", "A3", "A4", "A5", "A6"))
    assert sub_rec.source == "survey_mean"
    assert sub_rec.n_athletes == 6 and sub_rec.n_byes == 2 and sub_rec.n_matches == 5
    assert sub_rec.n_brackets_or_samples == 135


@REAL
def test_n12_synthetic_participants_hill_climb_and_parse_roundtrip():
    ids = tuple(f"P{i:02d}" for i in range(1, 13))
    df = _synthetic_participants(ids, mode="all", seed=17, with_constraints=True)
    cons = extract_constraints_from_participants(df)
    assert cons is not None and cons.seeds == ("P01", "P02", "P03", "P04")

    rec = recommend_fixture(participants=df, budget=400, baseline_samples=200, seed=3)
    assert rec.solver == "hill_climb" and rec.exact is False
    assert rec.evaluations == 400
    assert rec.n_athletes == 12 and rec.n_byes == 4 and rec.n_matches == 11
    assert rec.bracket == canonical(rec.bracket)
    assert is_feasible(rec.bracket, cons)
    assert rec.score > rec.random_mean

    formatted = format_bracket(rec.bracket)
    assert parse_bracket(formatted) == rec.bracket

    sc = score_fixture(formatted, participants=df, baseline_samples=200, seed=3)
    assert sc.score == pytest.approx(rec.score, abs=1e-12)
    assert sc.violations == ()


@REAL
def test_cli_smoke_score_and_recommend(tmp_path, capsys):
    rc_rec = main(["recommend", "--athletes", "A1,A2,A3,A4,A5,A6", "--seeds", "A1,A2"])
    assert rc_rec == 0
    out_rec = capsys.readouterr().out
    assert PROXY_WARNING in out_rec
    assert WIN_WARNING in out_rec
    assert "N=6 athletes, 2 bye(s), 5 matches" in out_rec

    rc_sc = main(["score", "--bracket", "((A1 A2) (A4 A7)) ((A3 A5) (A6 A8))"])
    assert rc_sc == 0
    out_sc = capsys.readouterr().out
    assert "Rank: 1/315" in out_sc
    assert "28.154561" in out_sc

    csv_path = tmp_path / "participants.csv"
    _synthetic_participants(
        ("N1", "N2", "N3", "N4", "N5"), mode="attrs", seed=9, with_constraints=True
    ).to_csv(csv_path, index=False)
    rc_csv = main(["recommend", "--participants", str(csv_path)])
    assert rc_csv == 0
    out_csv = capsys.readouterr().out
    assert "SMALL-SAMPLE MODEL" in out_csv
    assert "ridge/overall" in out_csv
    assert "3 bye(s)" in out_csv
