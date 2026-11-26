# SPDX-License-Identifier: GPL-2.0-only
"""Outcome-only demeaned synthetic control on the frozen thesis data."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from cbdc_scm import paths
from cbdc_scm.data.panel import outcome_matrix
from cbdc_scm.scm.outcome_only import demean, fit_outcome_only
from cbdc_scm.thesis import FIT_YEARS, POST_YEARS, outcomes

THESIS = pd.read_csv(paths.THESIS_CSV)
Y = outcomes(THESIS)  # Y_raw
donors15 = [c for c in Y.columns if c != "BS"]


def test_thesis_lead_estimate():
    r = fit_outcome_only(Y, "BS", donors15, FIT_YEARS, POST_YEARS)
    assert r.pre_mspe == pytest.approx(0.0078646514, rel=1e-8)
    expect = {
        "KN": 0.2679,
        "JM": 0.2477,
        "TT": 0.1706,
        "BZ": 0.1539,
        "DO": 0.0603,
        "FJ": 0.0552,
        "MU": 0.0443,
    }
    pos = r.w[r.w > 1e-4]
    assert set(pos.index) == set(expect) and all(
        pos[k] == pytest.approx(v, abs=1e-4) for k, v in expect.items()
    )
    assert r.gap.loc[2021] == pytest.approx(0.168, abs=1e-3)
    assert r.gap.loc[2022] == pytest.approx(-0.368, abs=1e-3)
    assert r.gap.loc[2023] == pytest.approx(-1.0235, abs=5e-4)
    assert r.post_pre_rmspe_ratio == pytest.approx(7.17, abs=1e-2)
    assert r.fit.certified_unique and r.gap_interval is None


def _intercept_sc(y, X):
    """``w`` minimising ``||y - alpha - X w||`` over the simplex and a free ``alpha``.

    Brute force, independent of demeaning and of ``simplex_lsq``: on each support
    the weights sum to one, so the last is eliminated and the rest, with
    ``alpha``, is an unconstrained least-squares fit. The best fit whose weights
    are all non-negative is the minimiser.
    """
    k, J = X.shape
    best, best_w = np.inf, None
    for size in range(1, J + 1):
        for *rest, last in itertools.combinations(range(J), size):
            D = np.column_stack([np.ones(k), X[:, rest] - X[:, [last]]])
            coef = np.linalg.lstsq(D, y - X[:, last], rcond=None)[0]
            w_support = np.append(coef[1:], 1.0 - coef[1:].sum())
            residual = y - X[:, last] - D @ coef
            if w_support.min() >= -1e-12 and residual @ residual < best:
                best = residual @ residual
                best_w = np.zeros(J)
                best_w[[*rest, last]] = w_support
    return best_w


_entries = st.floats(-1.0, 1.0, allow_nan=False, allow_subnormal=False)


@st.composite
def _panels(draw):
    """Y_raw for a treated unit "T" and 2-6 donors: fit years 2000.., one post year."""
    J = draw(st.integers(2, 6))
    T0 = draw(st.integers(J + 2, 12))
    # Every cell drawn (no fill value), so few panels have tied, non-unique weights.
    shape = (T0 + 1, J + 1)
    values = draw(arrays(np.float64, shape, elements=_entries, fill=st.nothing()))
    units = ["T", *(f"D{j}" for j in range(J))]
    return pd.DataFrame(values, index=range(2000, 2001 + T0), columns=units)


@settings(max_examples=200, deadline=None, derandomize=True, database=None)
@given(_panels())
def test_demeaned_equals_intercept_sc(panel):
    T0 = len(panel) - 1
    fit_years = range(2000, 2000 + T0)
    donors = list(panel.columns[1:])

    r = fit_outcome_only(panel, "T", donors, fit_years, range(2000 + T0, 2001 + T0))

    assume(r.fit.certified_unique)
    fit = panel.loc[list(fit_years)]
    w = _intercept_sc(fit["T"].to_numpy(), fit[donors].to_numpy())
    np.testing.assert_allclose(r.w.to_numpy(), w, rtol=0, atol=1e-9)


def test_demeaning_constant_applied_to_post_years():
    # The thesis's own demeaned column: every year minus its 2010-2020 mean, so
    # 2021-2023 keep that shift and are not re-meaned among themselves.
    thesis_dm = THESIS.pivot(index="year", columns="country", values="FIDR_PA_DM")
    pd.testing.assert_frame_equal(
        demean(Y, FIT_YEARS), thesis_dm, check_exact=False, rtol=0, atol=1e-14
    )

    r = fit_outcome_only(Y, "BS", donors15, FIT_YEARS, POST_YEARS)

    assert list(r.gap.index) == [*FIT_YEARS, *POST_YEARS]
    post = list(POST_YEARS)
    synthetic = thesis_dm.loc[post, donors15] @ r.w
    close = {"check_exact": False, "rtol": 0, "atol": 1e-12, "check_names": False}
    pd.testing.assert_series_equal(r.synthetic.loc[post], synthetic, **close)
    gap = thesis_dm.loc[post, "BS"] - synthetic
    pd.testing.assert_series_equal(r.gap.loc[post], gap, **close)


def test_demeaning_over_post_years_rejected():
    with pytest.raises(ValueError, match="post"):
        fit_outcome_only(
            Y, "BS", donors15, FIT_YEARS, POST_YEARS, demean=range(2010, 2024)
        )


def test_unknown_demean_string_raises():
    with pytest.raises(ValueError, match="'fit', 'none'"):
        fit_outcome_only(Y, "BS", donors15, FIT_YEARS, POST_YEARS, demean="full")


def test_missing_post_value_raises():
    # The committed panel: Barbados has no data after 2022. pandas would skip
    # the missing years and give a ratio over 2021-2022 alone.
    panel = pd.read_csv(paths.REPO / "data" / "processed" / "panel.csv")

    with pytest.raises(ValueError, match=r"'BB': \[2023, 2024\].*balanced_units"):
        fit_outcome_only(
            outcome_matrix(panel), "BS", donors15, FIT_YEARS, range(2021, 2025)
        )


def test_missing_demeaning_year_raises():
    # A demeaning year outside the fit years is checked too: pandas would take
    # the mean over the other years.
    Y_gap = Y.copy()
    Y_gap.loc[2010, "JM"] = math.nan

    with pytest.raises(ValueError, match=r"'JM': \[2010\]"):
        fit_outcome_only(
            Y_gap, "BS", donors15, range(2012, 2021), POST_YEARS, demean=FIT_YEARS
        )


def test_interpolation_flag():
    early, later = range(2010, 2016), range(2016, 2021)  # T0 = 6 < J = 15

    ag = fit_outcome_only(Y, "AG", [c for c in Y.columns if c != "AG"], early, later)
    bs = fit_outcome_only(Y, "BS", donors15, early, later)

    assert ag.pre_mspe < 1e-12 and ag.interpolation
    assert math.isnan(ag.post_pre_rmspe_ratio)  # never divided by about 0
    assert 6e-5 < bs.pre_mspe < 8e-5 and not bs.interpolation


def test_gap_interval_when_weights_not_unique():
    Y2 = Y.assign(KN2=Y["KN"])
    # A copy of KN in the fit years, shifted after.
    Y2.loc[list(POST_YEARS), "KN2"] += 1.0

    r = fit_outcome_only(Y2, "BS", [*donors15, "KN2"], FIT_YEARS, POST_YEARS)

    assert not r.fit.certified_unique
    interval = r.gap_interval
    assert list(interval.index) == list(POST_YEARS)
    assert list(interval.columns) == ["min", "max"]
    pair = r.w["KN"] + r.w["KN2"]  # either copy can carry the pair's whole weight
    np.testing.assert_allclose(interval["max"] - interval["min"], pair, atol=1e-7)
    gap = r.gap.loc[list(POST_YEARS)]
    assert np.all(interval["min"] <= gap + 1e-9)
    assert np.all(gap <= interval["max"] + 1e-9)
