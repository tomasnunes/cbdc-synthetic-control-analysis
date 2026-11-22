# SPDX-License-Identifier: GPL-2.0-only
"""Exact simplex least squares: KKT certificate, uniqueness and optimal-set ranges."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from scipy.optimize import minimize

from cbdc_scm import paths
from cbdc_scm.scm.simplex import gap_interval, simplex_lsq, uniqueness_ranges

FIT_YEARS = slice(2010, 2020)
POST_YEARS = slice(2021, 2023)
KKT_RESIDUALS = ("stationarity", "complementarity", "feasibility")


@pytest.fixture(scope="module")
def thesis():
    """``(B, a, Ypost)`` for the outcome-only thesis fit.

    The deposit rate FIDR_PA, demeaned by each country's 2010-2020 mean;
    B = Z0 (11 x 15 donors), a = Z1 (the Bahamas), Ypost = 2021-2023 donors.
    """
    frame = pd.read_csv(paths.THESIS_CSV)
    Y = frame.pivot(index="year", columns="country", values="FIDR_PA")
    Y = Y - Y.loc[FIT_YEARS].mean()
    donors = [c for c in Y.columns if c != "BS"]
    assert len(donors) == 15
    B = Y.loc[FIT_YEARS, donors].to_numpy()
    a = Y.loc[FIT_YEARS, "BS"].to_numpy()
    Ypost = Y.loc[POST_YEARS, donors].to_numpy()
    return B, a, Ypost


def test_thesis_outcome_only_fit(thesis):
    B, a, _ = thesis
    assert B.shape == (11, 15)

    f = simplex_lsq(B, a)

    assert f.objective / 11 == pytest.approx(0.0078646514, rel=1e-8)
    assert max(f.kkt[name] for name in KKT_RESIDUALS) <= 1e-10
    assert f.kkt["min_inactive_multiplier"] > 1e-10
    assert f.certified_unique and len(f.support) == 7
    assert f.w_range is None  # certified algebraically, no LP needed
    assert np.array_equal(f.support, np.flatnonzero(f.w > 0))


def _slsqp_objective(B, a):
    """SLSQP's objective at its answer, projected onto the simplex."""
    J = B.shape[1]
    result = minimize(
        lambda w: float(np.sum((a - B @ w) ** 2)),
        np.full(J, 1.0 / J),
        jac=lambda w: 2.0 * B.T @ (B @ w - a),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * J,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
        options={"ftol": 1e-14, "maxiter": 1000},
    )
    w = np.clip(result.x, 0.0, None)
    w /= w.sum()
    return float(np.sum((a - B @ w) ** 2))


_entries = st.floats(-1.0, 1.0, allow_nan=False, allow_subnormal=False)


@st.composite
def _problems(draw):
    k = draw(st.integers(1, 12))
    J = draw(st.integers(1, 20))
    B = draw(arrays(np.float64, (k, J), elements=_entries))
    a = draw(arrays(np.float64, k, elements=_entries))
    return B, a


@settings(max_examples=200, deadline=None, derandomize=True, database=None)
@given(_problems())
def test_random_problems_match_slsqp_and_kkt(problem):
    B, a = problem

    f = simplex_lsq(B, a)

    assert f.objective == pytest.approx(float(np.sum((a - B @ f.w) ** 2)), abs=1e-14)
    assert f.objective <= _slsqp_objective(B, a) + 1e-12
    assert max(f.kkt[name] for name in KKT_RESIDUALS) <= 1e-10


def test_duplicate_donor_not_unique(thesis):
    B, a, Ypost = thesis
    j = int(np.argmax(simplex_lsq(B, a).w))
    B2 = np.column_stack([B, B[:, j]])
    copies = [j, B.shape[1]]

    f = simplex_lsq(B2, a)

    assert not f.certified_unique
    assert f.w_range is not None
    widths = f.w_range[:, 1] - f.w_range[:, 0]
    assert np.all(widths[copies] > 1e-7)
    pair = f.w[copies].sum()
    for c in copies:  # either copy can carry the pair's whole weight
        assert f.w_range[c] == pytest.approx([0.0, pair], abs=1e-7)

    same_post = np.column_stack([Ypost, Ypost[:, j]])
    interval = gap_interval(B2, f.w, same_post)
    assert interval.shape == (Ypost.shape[0], 2)
    assert np.all(interval[:, 1] - interval[:, 0] <= 1e-7)  # numerically 0
    assert interval[:, 0] == pytest.approx(same_post @ f.w, abs=1e-7)

    shifted_post = np.column_stack([Ypost, Ypost[:, j] + 1.0])
    interval = gap_interval(B2, f.w, shifted_post)
    assert interval[:, 1] - interval[:, 0] == pytest.approx(np.full(3, pair), abs=1e-7)


def test_uniqueness_ranges_collapse_on_thesis(thesis):
    B, a, _ = thesis
    f = simplex_lsq(B, a)

    ranges = uniqueness_ranges(B, f.w)

    assert ranges.shape == (15, 2)
    assert np.all(ranges[:, 1] - ranges[:, 0] <= 1e-7)  # observed max 2.08e-8
    assert np.all(ranges[:, 0] <= f.w + 1e-9) and np.all(f.w <= ranges[:, 1] + 1e-9)
