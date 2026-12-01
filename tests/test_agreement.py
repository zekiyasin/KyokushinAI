"""Tests for kyokushinai.agreement (synthetic matrices; real data only for shape/CI checks)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from kyokushinai.agreement import (
    icc,
    jackknife_se,
    krippendorff_alpha,
    rating_matrix,
    respondent_groups,
    summarize,
)
from kyokushinai.data import ANON_DIR, first_response_only, load_ratings

# Shrout & Fleiss (1979), Table 2: 6 targets x 4 judges.
SF = np.array(
    [
        [9, 2, 5, 8],
        [6, 1, 3, 2],
        [8, 4, 6, 8],
        [7, 1, 2, 6],
        [10, 5, 6, 9],
        [6, 2, 4, 7],
    ],
    dtype=float,
)


def test_icc_shrout_fleiss_published_values():
    out = icc(SF)
    assert out["icc2_1"] == pytest.approx(0.29, abs=0.005)
    assert out["icc3_1"] == pytest.approx(0.71, abs=0.005)
    assert out["icc2_k"] == pytest.approx(0.62, abs=0.005)
    assert out["icc3_k"] == pytest.approx(0.91, abs=0.005)


def test_icc_matches_hand_anova():
    # Independent route: sums of squares by explicit loops.
    n, k = SF.shape
    grand = SF.mean()
    ssr = k * sum((SF[i].mean() - grand) ** 2 for i in range(n))
    ssc = n * sum((SF[:, j].mean() - grand) ** 2 for j in range(k))
    sse = sum((SF[i, j] - SF[i].mean() - SF[:, j].mean() + grand) ** 2
              for i in range(n) for j in range(k))
    msr, msc, mse = ssr / (n - 1), ssc / (k - 1), sse / ((n - 1) * (k - 1))
    out = icc(SF)
    assert (out["msr"], out["msc"], out["mse"]) == pytest.approx((msr, msc, mse))
    assert out["icc3_k"] == pytest.approx((msr - mse) / msr)
    assert out["icc3_1"] == pytest.approx((msr - mse) / (msr + (k - 1) * mse))
    assert out["icc2_1"] == pytest.approx(
        (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)
    )


def test_icc_rejects_degenerate_input():
    with pytest.raises(ValueError):
        icc(np.ones((5, 1)))
    with pytest.raises(ValueError):
        icc(np.array([[1.0, np.nan], [2.0, 3.0]]))


def test_alpha_perfect_agreement_is_one():
    m = np.array([[1, 1, 1], [3, 3, 3], [5, 5, 5], [2, 2, 2]], dtype=float)
    assert krippendorff_alpha(m, "interval") == pytest.approx(1.0)
    assert krippendorff_alpha(m, "ordinal") == pytest.approx(1.0)


def test_alpha_hand_computed_interval():
    # Units [1,1], [2,3], [3,3]: D_o = 1/3, D_e = 58/30, alpha = 24/29 (worked by hand).
    m = np.array([[1, 1], [2, 3], [3, 3]], dtype=float)
    assert krippendorff_alpha(m, "interval") == pytest.approx(24 / 29)


def test_alpha_hand_computed_ordinal():
    # Same data; n_1=2, n_2=1, n_3=3. delta(1,2)=(2+1-1.5)^2=2.25, delta(2,3)=(1+3-2)^2=4,
    # delta(1,3)=(6-2.5)^2=12.25. D_o = (2*4)/6 = 4/3.
    # D_e = 2*(2*1*2.25 + 2*3*12.25 + 1*3*4) / 30 = 2*(4.5+73.5+12)/30 = 6.
    m = np.array([[1, 1], [2, 3], [3, 3]], dtype=float)
    assert krippendorff_alpha(m, "ordinal") == pytest.approx(1 - (4 / 3) / 6)


def test_alpha_invariant_to_row_and_column_order():
    rng = np.random.default_rng(1)
    m = rng.integers(1, 6, size=(12, 7)).astype(float)
    shuffled = m[rng.permutation(12)][:, rng.permutation(7)]
    for level in ("interval", "ordinal"):
        assert krippendorff_alpha(shuffled, level) == pytest.approx(krippendorff_alpha(m, level))
    assert icc(shuffled)["icc2_k"] == pytest.approx(icc(m)["icc2_k"])


def test_alpha_rejects_bad_level_and_constant_matrix_is_nan():
    with pytest.raises(ValueError):
        krippendorff_alpha(np.ones((3, 2)), "nominal")
    assert np.isnan(krippendorff_alpha(np.full((3, 2), 4.0)))


def test_rating_matrix_rejects_missing_cell():
    frame = pd.DataFrame(
        {
            "response_id": [1, 1, 2],
            "pair_id": ["A1-A2", "A1-A3", "A1-A2"],
            "rating": [3, 4, 5],
        }
    )
    with pytest.raises(ValueError, match="missing"):
        rating_matrix(frame)


needs_real = pytest.mark.skipif(not ANON_DIR.exists(), reason="data/anon not generated yet")


def test_jackknife_se_hand_computed():
    # Columns 0,1 belong to respondent "a", column 2 to "b", column 3 to "c"; statistic = grand
    # mean. Leave-out means: drop a -> (5+7)/2... computed by hand below.
    m = np.array([[1.0, 3.0, 5.0, 7.0], [2.0, 4.0, 6.0, 8.0]])
    groups = ["a", "a", "b", "c"]
    # grand mean after removing a: cols 5,7 / 6,8 -> 6.5 ; removing b: 1,3,7 / 2,4,8 -> 4.1666..;
    # removing c: 1,3,5 / 2,4,6 -> 3.5
    t = np.array([6.5, 25 / 6, 3.5])
    expected = np.sqrt(2 / 3 * np.sum((t - t.mean()) ** 2))
    got = jackknife_se(m, lambda x: float(x.mean()), groups)
    assert got == pytest.approx(expected)


def test_jackknife_removes_all_columns_of_a_respondent():
    m = np.arange(12, dtype=float).reshape(2, 6)
    seen = []

    def stat(x):
        seen.append(x.shape[1])
        return float(x.sum())

    jackknife_se(m, stat, ["a", "a", "a", "b", "c", "c"])
    assert sorted(seen) == [3, 4, 5]  # 6 columns minus 3 (a), 1 (b), 2 (c)


def test_jackknife_validates_groups():
    m = np.ones((3, 4))
    with pytest.raises(ValueError):
        jackknife_se(m, lambda x: 0.0, ["a", "b"])
    with pytest.raises(ValueError):
        jackknife_se(m, lambda x: 0.0, ["a", "a", "b", "b"])


@pytest.fixture(scope="module")
def real():
    return load_ratings()


@needs_real
def test_rating_matrix_real_shapes(real):
    assert rating_matrix(real).shape == (28, 45)
    assert rating_matrix(first_response_only(real)).shape == (28, 42)


@needs_real
def test_respondent_groups_real_counts(real):
    assert len(respondent_groups(real)) == 45
    assert len(set(respondent_groups(real))) == 42
    assert len(set(respondent_groups(first_response_only(real)))) == 42


@needs_real
def test_summarize_real_interval_and_determinism(real):
    table = summarize(real)
    assert list(table.columns) == [
        "measure", "value", "se", "lower", "upper", "n_pairs", "n_raters", "n_respondents",
    ]  # fmt: skip
    assert set(table["n_pairs"]) == {28}
    assert set(table["n_raters"]) == {45}
    assert set(table["n_respondents"]) == {42}
    assert ((table["lower"] < table["value"]) & (table["value"] < table["upper"])).all()
    centre = (table["lower"] + table["upper"]) / 2
    assert centre.to_numpy() == pytest.approx(table["value"].to_numpy())
    pd.testing.assert_frame_equal(table, summarize(real))
    sens = summarize(first_response_only(real))
    assert set(sens["n_raters"]) == {42} and set(sens["n_respondents"]) == {42}
