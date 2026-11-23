# SPDX-License-Identifier: GPL-2.0-only
"""``synth()`` at R's V reproduces R's W, loss and gaps."""

from __future__ import annotations

import math

import numpy as np
import pytest

from cbdc_scm import paths
from cbdc_scm.scm import hexio
from cbdc_scm.scm.synth_r.dataprep import DataPrep
from cbdc_scm.scm.synth_r.synth import normalize_v, synth

# (case, run label). germany_train uses ADH's ipop settings from its spec; every
# other case uses the defaults.
ORACLE = [
    ("thesis_main", "All"),
    ("thesis_default_optim", "default"),
    *[(f"thesis_loo_{c}", "All") for c in (4, 5, 7, 8, 13, 14, 16)],
    *[(f"thesis_placebo_{c}", "All") for c in range(2, 17)],
    ("thesis_window_2014", "All"),
    ("basque", "default"),
    ("prop99", "default"),
    ("germany_main", "default"),
    ("germany_train", "default_adhipop"),
    ("germany_cv", "customV_from_train"),
]

# Ruling R19: these outcomes are levels (up to ~4e4), so an absolute 1e-12 gap is
# below one ulp, and LAPACK rounding that ipop amplifies moves W by ~1e-12. They
# get 1e-10 bounds on W, on loss_v relative to itself, and on the gap relative to
# the outcome scale.
LEVEL_CASES = {"prop99", "germany_main", "germany_train", "germany_cv"}


def load(name: str) -> dict:
    return hexio.load(paths.FIXTURES / f"{name}.json")


def matrices(fixture: dict) -> dict:
    return {
        name: fixture[name] for name in ("X1", "X0", "Z1", "Z0", "Y1plot", "Y0plot")
    }


def ipop_kwargs(fixture: dict) -> dict:
    settings = fixture["spec"]["ipop"]
    if settings is None:
        return {}
    return {
        "margin_ipop": settings["margin"],
        "sigf_ipop": settings["sigf"],
        "bound_ipop": settings["bound"],
    }


@pytest.mark.parametrize("case,label", ORACLE)
def test_fixed_v_matches_r(case, label):
    fixture = load(case)
    run = fixture["runs"][label]

    r = synth(**matrices(fixture), custom_v=run["solution_v"], **ipop_kwargs(fixture))

    d_w = np.max(np.abs(r.solution_w - run["solution_w"]))
    d_loss_v = abs(r.loss_v - run["loss_v"])
    d_gap = np.max(np.abs(r.gap - run["gap"]))
    assert abs(r.loss_w - run["loss_w"]) <= 1e-12 * max(1, run["loss_w"])
    if case in LEVEL_CASES:
        assert d_w <= 1e-10
        assert d_loss_v <= 1e-10 * run["loss_v"]
        assert d_gap <= 1e-10 * np.max(np.abs(fixture["Y0plot"]))
    else:
        assert d_w <= 1e-12
        assert d_loss_v <= 1e-12 * max(1, run["loss_v"])
        assert d_gap <= 1e-12


def test_dataprep_argument_matches_keywords():
    fixture = load("thesis_main")
    v = fixture["runs"]["All"]["solution_v"]
    dp = DataPrep(
        **matrices(fixture),
        predictor_names=fixture["predictor_names"],
        treated_id=fixture["treated_id"],
        control_ids=fixture["control_ids"],
        optimize_years=fixture["optimize_years"],
        plot_years=fixture["plot_years"],
    )

    by_dp = synth(dp, custom_v=v)
    by_kw = synth(**matrices(fixture), custom_v=v)

    for name in ("solution_w", "solution_v", "synthetic", "gap"):
        assert getattr(by_dp, name).tobytes() == getattr(by_kw, name).tobytes()
    assert (by_dp.loss_v, by_dp.loss_w) == (by_kw.loss_v, by_kw.loss_w)
    assert by_dp.predictor_names == fixture["predictor_names"]
    assert by_dp.control_ids == fixture["control_ids"]
    assert by_dp.plot_years == fixture["plot_years"]


def test_v_normalisation_sequential_sum():
    fixture = load("thesis_main")
    run = fixture["runs"]["All"]
    expected = np.asarray(run["solution_v"])
    # synth() kept nlminb from the equal-weights start, and set
    # solution.v <- abs(par) / sum(abs(par)).
    table = run["optimx"]["equal_weights"]
    par = table["par"][table["method"].index("nlminb")]
    a = np.abs(par)

    assert normalize_v(par).tobytes() == expected.tobytes()
    # This case tells the sums apart: a pairwise (np.sum) or an exact
    # (math.fsum) sum misses R's bits.
    assert (a / np.sum(a)).tobytes() != expected.tobytes()
    assert (a / math.fsum(a)).tobytes() != expected.tobytes()
    # synth()'s custom_v path divides by the same left-to-right sum.
    r = synth(**matrices(fixture), custom_v=a)
    assert r.solution_v.tobytes() == expected.tobytes()
