"""kyokushinai.winprob: assumed logistic win probabilities (plan K-7). Synthetic strengths."""

import numpy as np
import pandas as pd
import pytest

from kyokushinai.data import ANON_DIR, ATHLETES
from kyokushinai.winprob import K_MAIN, K_VALUES, real_strength, win_matrix

REAL = pytest.mark.skipif(not ANON_DIR.exists(), reason="data/anon not generated yet")

# Synthetic strengths (not real athletes).
STRENGTH = pd.Series([3.0, 3.5, 2.2, 4.1], index=["A1", "A2", "A3", "A4"])


def test_fixed_k_grid():
    assert K_VALUES == (0.0, 1.0, 2.0, 5.0)
    assert K_MAIN == 2.0


@pytest.mark.parametrize("k", [0.0, 1.0, 2.0, 5.0, 1e6])
def test_complement_diagonal_and_labels(k):
    w = win_matrix(STRENGTH, k)
    assert list(w.index) == list(w.columns) == list(STRENGTH.index)
    arr = w.to_numpy()
    assert np.isnan(np.diag(arr)).all()
    off = ~np.eye(4, dtype=bool)
    assert np.array_equal((arr + arr.T)[off], np.ones(12))
    assert ((arr[off] >= 0) & (arr[off] <= 1)).all()


def test_hand_value():
    # gap A2 - A1 = 0.5, k = 2 -> 1 / (1 + exp(-1))
    w = win_matrix(STRENGTH, 2.0)
    assert w.loc["A2", "A1"] == pytest.approx(1 / (1 + np.exp(-1.0)), abs=1e-15)


def test_k_zero_is_coin_flip():
    arr = win_matrix(STRENGTH, 0.0).to_numpy()
    off = ~np.eye(4, dtype=bool)
    assert (arr[off] == 0.5).all()


def test_monotone_in_strength_and_k():
    for k in (1.0, 2.0, 5.0):
        w = win_matrix(STRENGTH, k)
        for a in STRENGTH.index:
            for b in STRENGTH.index:
                if STRENGTH[a] > STRENGTH[b]:
                    assert w.loc[a, b] > 0.5
    # A4 beats A3 more surely as k grows
    probs = [win_matrix(STRENGTH, k).loc["A4", "A3"] for k in K_VALUES]
    assert probs == sorted(probs) and probs[0] < probs[-1]


def test_large_k_is_deterministic_without_overflow():
    with np.errstate(all="raise"):
        w = win_matrix(STRENGTH, 1e6)
    assert w.loc["A4", "A3"] == 1.0 and w.loc["A3", "A4"] == 0.0


@pytest.mark.parametrize("k", [-1.0, float("nan"), float("inf")])
def test_bad_k(k):
    with pytest.raises(ValueError):
        win_matrix(STRENGTH, k)


def test_bad_strength():
    with pytest.raises(ValueError):
        win_matrix(pd.Series([1.0, 2.0], index=["A1", "A1"]), 1.0)
    with pytest.raises(ValueError):
        win_matrix(pd.Series([1.0, np.nan], index=["A1", "A2"]), 1.0)


@REAL
def test_real_strength():
    s = real_strength()
    assert list(s.index) == list(ATHLETES)
    assert np.isfinite(s.to_numpy()).all()
    assert ((s >= 1) & (s <= 5)).all()
