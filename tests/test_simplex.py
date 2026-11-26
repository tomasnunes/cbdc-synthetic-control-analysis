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

from cbdc_scm import paths, specs
from cbdc_scm.scm import simplex
from cbdc_scm.scm.outcome_only import fit_outcome_only
from cbdc_scm.scm.simplex import gap_interval, simplex_lsq, uniqueness_ranges
from cbdc_scm.thesis import outcomes

FIT_YEARS = slice(2010, 2020)
POST_YEARS = slice(2021, 2023)
KKT_RESIDUALS = ("stationarity", "complementarity", "feasibility")


@pytest.fixture(scope="module")
def thesis():
    """``(B, a, Ypost)`` for the outcome-only thesis fit.

    The deposit rate FIDR_PA, demeaned by each country's 2010-2020 mean;
    B = Z0 (11 x 15 donors), a = Z1 (the Bahamas), Ypost = 2021-2023 donors.
    """
    Y = outcomes(pd.read_csv(paths.THESIS_CSV))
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


def test_duplicate_donor_not_certified_on_level_data():
    # GDP per capita, up to about 3.8e4: the copy's multiplier is rounding noise
    # of about eps * max|B'B|, far above an unscaled 1e-10.
    case = specs.load()["germany_main"]
    data = pd.read_csv(paths.REPO / case.data)
    Y = data.pivot(
        index=case.time_variable, columns=case.unit_variable, values=case.dependent
    )
    fit_years = case.optimize
    post_years = [y for y in case.plot if y > max(fit_years)]
    base = fit_outcome_only(Y, case.treated, case.controls, fit_years, post_years)
    Y = Y.assign(copy=Y[base.w.idxmax()])
    Y.loc[post_years, "copy"] += 1000.0  # an exact copy in the fit years only
    donors = [*case.controls, "copy"]

    r = fit_outcome_only(Y, case.treated, donors, fit_years, post_years)

    assert not r.fit.certified_unique
    assert r.gap_interval is not None


@pytest.mark.parametrize("start", ["vertex", "uniform"])
def test_active_set_from_a_bad_start(thesis, monkeypatch, start):
    # NNLS already lands on the optimum, so only a bad start makes the active
    # set release, block and stop on its own.
    B, a, _ = thesis
    rng = np.random.default_rng(0)
    problems = [(B, a)] + [
        (rng.uniform(-1, 1, (k, J)), rng.uniform(-1, 1, k))
        for k, J in [(3, 8), (6, 12), (10, 20), (12, 5)]
    ]
    # An exact fit with an optimal weight of 1e-4: the last release is on a
    # multiplier of about 1e-4, so a loose release tolerance stops short.
    B_tiny = rng.uniform(-1, 1, (6, 12))
    problems.append((B_tiny, B_tiny[:, [3, 7, 9]] @ [0.6, 0.4 - 1e-4, 1e-4]))
    expected = [simplex_lsq(B, a).objective for B, a in problems]

    def bad_start(B, a):
        J = B.shape[1]
        if start == "uniform":
            return np.full(J, 1.0 / J)
        return np.eye(J)[0]  # a vertex off the thesis support

    monkeypatch.setattr(simplex, "_nnls_start", bad_start)
    for (B, a), objective in zip(problems, expected, strict=True):
        f = simplex_lsq(B, a)

        assert f.objective == pytest.approx(objective, abs=1e-12)
        assert max(f.kkt[name] for name in KKT_RESIDUALS) <= 1e-10


def test_noisy_release_does_not_stop_the_active_set(monkeypatch):
    # min ||a - w||^2 with a inside the simplex: the minimiser is a. From the
    # vertex e0 the most negative multiplier is w2's; the patched face step
    # blocks w2 at once, as rounding noise would. The solver must fix w2 again,
    # release w1 and go on to a, not stop at e0.
    a = np.array([0.2, 0.3, 0.5])
    face_step, patched = simplex._face_step, []

    def noisy_once(G_FF, r_F):
        if r_F.size == 2 and not patched:  # the first two-weight face, {0, 2}
            patched.append(True)
            return np.array([1e-6, -1e-6])
        return face_step(G_FF, r_F)

    monkeypatch.setattr(simplex, "_face_step", noisy_once)
    w = simplex._active_set(np.eye(3), -a, np.eye(3)[0], release=1e-11)

    assert patched
    np.testing.assert_allclose(w, a, rtol=0, atol=1e-12)


def test_rank_condition_blocks_certificate(monkeypatch):
    # Columns 0 and 1 are equal. Started with the weight split between them,
    # the solver keeps the split: the support is rank-deficient although the
    # zero weight's multiplier is strictly positive (4).
    B = np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    a = np.array([2.0, -1.0])
    monkeypatch.setattr(simplex, "_nnls_start", lambda B, a: np.array([0.5, 0.5, 0]))

    f = simplex_lsq(B, a)

    assert list(f.support) == [0, 1]
    assert f.kkt["min_inactive_multiplier"] == pytest.approx(4.0)
    assert not f.certified_unique
    assert f.w_range is not None


def test_lp_collapse_certifies():
    # w = (.5, .5, 0) is the only minimiser, but the fit is exact, so every
    # multiplier is 0: the algebraic certificate fails and the LP ranges decide.
    B = np.array([[1.0, -1.0, 0.0], [0.0, 0.0, 1.0]])
    a = np.zeros(2)

    f = simplex_lsq(B, a)

    np.testing.assert_allclose(f.w, [0.5, 0.5, 0.0], rtol=0, atol=1e-12)
    assert f.kkt["min_inactive_multiplier"] == pytest.approx(0.0, abs=1e-12)
    assert f.w_range is not None
    assert f.certified_unique
