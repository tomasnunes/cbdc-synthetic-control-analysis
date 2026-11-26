# SPDX-License-Identifier: GPL-2.0-only
"""Placebo, leave-one-out, in-time and donor-pool inference on the thesis data."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pandas as pd
import pytest

from cbdc_scm import paths
from cbdc_scm.scm import hexio
from cbdc_scm.scm.inference import (
    PlaceboTable,
    balanced_units,
    donor_pool_table,
    in_time_placebo,
    leave_one_out,
    oo_estimator,
    placebo_in_space,
    rank_placebos,
    synth_r_estimator,
)
from cbdc_scm.scm.outcome_only import fit_outcome_only
from cbdc_scm.scm.synth_r.dataprep import DataPrep
from cbdc_scm.thesis import ECCU, FIT_YEARS, JAMDEX, POST_YEARS, outcomes

PRE, POST = FIT_YEARS, POST_YEARS

Y = outcomes(pd.read_csv(paths.THESIS_CSV))  # Y_raw
units16 = list(Y.columns)
donors15 = [c for c in units16 if c != "BS"]

# R's as-published runs (label "All"): the main fit and the 15 placebos, by unit.
R_RUNS = {
    f["treated_name"]: f
    for f in (
        hexio.load(paths.FIXTURES / f"{name}.json")
        for name in ["thesis_main", *(f"thesis_placebo_{c}" for c in range(2, 17))]
    )
}


def r_fixture_dataprep(treated, donors):
    """The DataPrep R used for ``treated``; its pool must be ``donors``."""
    f = R_RUNS[treated]
    assert sorted(donors) == sorted(f["control_names"])
    return DataPrep(
        X0=f["X0"],
        X1=f["X1"],
        Z0=f["Z0"],
        Z1=f["Z1"],
        Y0plot=f["Y0plot"],
        Y1plot=f["Y1plot"],
        predictor_names=f["predictor_names"],
        treated_id=f["treated_id"],
        control_ids=f["control_ids"],
        optimize_years=f["optimize_years"],
        plot_years=f["plot_years"],
    )


def r_ratio(fixture):
    """Post/pre RMSPE ratio of R's own gap."""
    gap = pd.Series(fixture["runs"]["All"]["gap"], index=fixture["plot_years"])
    pre_mspe = np.mean(gap.loc[list(PRE)] ** 2)
    return math.sqrt(np.mean(gap.loc[list(POST)] ** 2) / pre_mspe)


def test_reproduces_r_placebo_ratios_from_r_weights():
    v_by_unit = {u: f["runs"]["All"]["solution_v"] for u, f in R_RUNS.items()}
    estimator = synth_r_estimator(r_fixture_dataprep, v_by_unit)

    t = placebo_in_space(estimator, units16, "BS", PRE, POST)

    # Gaps at 1e-12 absolute; ratios divide by a pre-RMSPE as small as 0.06,
    # which amplifies gap error ~17x, so they are compared relatively.
    for u, f in R_RUNS.items():
        gap = t.fits[u].gap
        np.testing.assert_allclose(gap, f["runs"]["All"]["gap"], rtol=0, atol=1e-12)
    expected = pd.Series({u: r_ratio(f) for u, f in R_RUNS.items()})
    assert sorted(t.ratios.index) == sorted(units16)
    np.testing.assert_allclose(t.ratios.loc[expected.index], expected, rtol=1e-12)
    # As published: the Bahamas ranks first of 16, at the floor.
    assert (t.rank, t.n) == (1, 16) and t.excluded == []
    assert t.p == pytest.approx(0.0625) and t.p_floor == pytest.approx(1 / 16)
    assert t.ratios["BS"] == pytest.approx(6.62, abs=1e-2)
    assert t.ratios["VC"] == pytest.approx(5.38, abs=1e-2)
    poor_fit_out = t.excluding_poor_fit
    assert (poor_fit_out.rank, poor_fit_out.n) == (1, 9)


def test_missing_r_v_names_the_unit():
    estimator = synth_r_estimator(r_fixture_dataprep, {"BS": [1.0] * 9})

    with pytest.raises(KeyError, match="VC"):
        estimator("VC", [c for c in units16 if c != "VC"])


def test_outcome_only_placebo_rank():
    t = placebo_in_space(oo_estimator(Y, PRE, POST), units16, "BS", PRE, POST)
    assert (t.rank, t.n) == (2, 16) and t.p == pytest.approx(0.125)
    assert t.p_floor == pytest.approx(1 / 16)
    assert t.ratios.idxmax() == "VC"
    assert t.ratios["VC"] == pytest.approx(11.09, abs=1e-2)
    assert t.ratios["BS"] == pytest.approx(7.17, abs=1e-2) and t.excluded == []


def test_leave_one_out_all_negative():
    main = fit_outcome_only(Y, "BS", donors15, PRE, POST)

    loo = leave_one_out(oo_estimator(Y, PRE, POST), "BS", donors15, main.w)

    # gap 2023 per dropped donor; the pins are 3-dp printouts
    expect = {
        "BZ": -0.789,
        "KN": -1.161,
        "TT": -0.947,
        "JM": -0.438,
        "FJ": -1.160,
        "MU": -1.140,
        "DO": -0.693,
    }
    assert set(loo) == set(expect)
    for donor, gap_2023 in expect.items():
        assert donor not in loo[donor].w.index
        assert loo[donor].gap.loc[2023] == pytest.approx(gap_2023, abs=1e-3)


def test_donor_pool_table():
    no_dcash = [c for c in donors15 if c not in ECCU]
    peg = ["BB", "BZ", *ECCU]
    pools = {
        "all15": donors15,
        "noDCash": no_dcash,
        "noDCash_noJAMDEX": [c for c in no_dcash if c not in JAMDEX],
        "pegOnly": peg,
        "pegTT": [*peg, "TT"],
    }

    table = donor_pool_table(Y, "BS", pools, PRE, POST)

    # (donors, pre-MSPE, 2023 gap, rank, n), as in docs/replication-notes.md
    expect = {
        "all15": (15, 0.0079, -1.023, 2, 16),
        "noDCash": (7, 0.0089, -1.148, 1, 8),
        "noDCash_noJAMDEX": (6, 0.0173, -0.438, 4, 7),
        "pegOnly": (10, 0.0491, 0.123, 10, 11),
        "pegTT": (11, 0.0302, -0.229, 8, 12),
    }
    assert list(table.columns) == ["donors", "pre_mspe", "gap_end", "rank", "n", "p"]
    assert list(table.index) == list(expect)
    for pool, (donors, pre_mspe, gap_end, rank, n) in expect.items():
        row = table.loc[pool]
        assert row["donors"] == donors
        assert row["pre_mspe"] == pytest.approx(pre_mspe, abs=1e-4)
        assert row["gap_end"] == pytest.approx(gap_end, abs=1e-3)
        assert (row["rank"], row["n"]) == (rank, n)
        assert row["p"] == pytest.approx(rank / n)


def test_in_time_placebo():
    fake_2016 = in_time_placebo(Y, "BS", donors15, fake_year=2016)  # fit 2010-2015
    fake_2017 = in_time_placebo(Y, "BS", donors15, fake_year=2017)  # fit 2010-2016

    assert not any("ratio" in f.name for f in dataclasses.fields(fake_2016))
    assert list(fake_2016.gap.index) == list(range(2016, 2021))
    np.testing.assert_allclose(
        fake_2016.gap, [0.187, 0.258, 0.133, -0.460, -0.057], rtol=0, atol=1e-3
    )
    assert fake_2016.max_abs_gap == pytest.approx(0.460, abs=1e-3)
    assert not fake_2016.interpolation
    assert list(fake_2016.w.index) == donors15
    assert fake_2016.w.sum() == pytest.approx(1.0)
    assert list(fake_2017.gap.index) == list(range(2017, 2021))
    assert fake_2017.max_abs_gap == pytest.approx(0.664, abs=1e-3)


def test_interpolating_placebo_excluded():
    pre, post = range(2010, 2016), range(2016, 2021)  # T0 = 6 < J = 15

    t = placebo_in_space(oo_estimator(Y, pre, post), units16, "BS", pre, post)

    assert set(t.excluded) == {"AG", "MS"}  # pre-RMSPE about 1e-16
    assert not set(t.excluded) & set(t.ratios.index)
    assert t.n == 14 and len(t.ratios) == 14
    assert np.isfinite(t.ratios).all()
    assert t.excluding_poor_fit.excluded == t.excluded


def assert_same_table(table: PlaceboTable, other: PlaceboTable) -> None:
    """Equal ratios, pre-MSPE, rank, n, p, floor and exclusions."""
    pd.testing.assert_series_equal(table.ratios, other.ratios)
    pd.testing.assert_series_equal(table.pre_mspe, other.pre_mspe)
    fields = ("rank", "n", "p", "p_floor", "excluded")
    assert [getattr(table, f) for f in fields] == [getattr(other, f) for f in fields]


def test_placebo_table_exposes_fits_and_pre_mspe():
    pre, post = range(2010, 2016), range(2016, 2021)  # AG and MS interpolate

    t = placebo_in_space(oo_estimator(Y, pre, post), units16, "BS", pre, post)

    assert list(t.fits) == units16 and list(t.pre_mspe.index) == units16
    assert set(t.excluded) == {"AG", "MS"}
    assert all(t.pre_mspe[u] == fit.pre_mspe for u, fit in t.fits.items())
    ranked = rank_placebos({u: fit.gap for u, fit in t.fits.items()}, "BS", pre, post)
    assert ranked.fits is None
    assert_same_table(ranked, t)
    assert_same_table(ranked.excluding_poor_fit, t.excluding_poor_fit)


def test_treated_interpolating_raises():
    pre, post = range(2010, 2016), range(2016, 2021)  # AG interpolates

    with pytest.raises(ValueError, match="AG.*interpolates"):
        placebo_in_space(oo_estimator(Y, pre, post), units16, "AG", pre, post)


@pytest.mark.parametrize("unit, year", [("A", 2013), ("T", 2010)])
def test_mspe_does_not_skip_missing(unit, year):
    years = [2010, 2011, 2012, 2013]
    gaps = {
        "T": pd.Series([0.1, -0.1, 0.5, 0.6], index=years),
        "A": pd.Series([0.2, -0.2, 0.3, 0.4], index=years),
    }
    # A placebo missing a post year; the treated unit missing a pre year.
    gaps[unit].loc[year] = np.nan

    with pytest.raises(ValueError, match=rf"\['{unit}'\].*balanced_units"):
        rank_placebos(gaps, "T", range(2010, 2012), range(2012, 2014))


def test_balanced_units_drops_brb_after_2022():
    panel = Y.reindex(range(2010, 2025))
    panel.loc[2024] = panel.loc[2023]
    panel.loc[[2023, 2024], "BB"] = np.nan  # BB ends 2022
    panel.loc[2010, "AG"] = np.nan  # AG starts 2011

    def without(*dropped):
        return [u for u in units16 if u not in dropped]

    assert balanced_units(panel, 2010, 2024) == without("AG", "BB")
    assert balanced_units(panel, 2011, 2024) == without("BB")
    assert balanced_units(panel, 2010, 2022) == without("AG")
    assert balanced_units(panel, 2011, 2022) == units16
    assert balanced_units(Y, 2010, 2024) == []  # no unit has 2024 data
