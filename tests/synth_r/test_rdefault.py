# SPDX-License-Identifier: GPL-2.0-only
"""``synth(optimizer="R-default")`` retraces Synth's default V search.

The port's Nelder-Mead runs are held to R's on every machine. A full search is
held to R's W only when Nelder-Mead wins it on this machine: BFGS's line search
amplifies the last bits that the BLAS build leaves in fn.V, so where a BFGS run
ends, and whether it beats Nelder-Mead, depends on the machine.
"""

from __future__ import annotations

import functools

import numpy as np
import pytest

from cbdc_scm.scm.synth_r.roptim import optim
from cbdc_scm.scm.synth_r.scaling import scale_predictors
from cbdc_scm.scm.synth_r.synth import (
    BFGS_WARNING,
    SynthResult,
    fn_v,
    normalize_v,
    regression_start,
    solve_w,
    synth,
)

MATRICES = ("X1", "X0", "Z1", "Z0", "Y1plot", "Y0plot")


@pytest.fixture(scope="module")
def run_rdefault(load_fixture):
    """``run_rdefault(case)``: Python's R-default search on the fixture's
    matrices and ipop settings, once per case."""

    @functools.cache
    def run(case: str) -> SynthResult:
        fixture = load_fixture(case)
        ipop = fixture["spec"]["ipop"] or {}
        return synth(
            **{name: fixture[name] for name in MATRICES},
            optimizer="R-default",
            **{f"{key}_ipop": value for key, value in ipop.items()},
        )

    return run


def weights(fixture: dict, r: SynthResult) -> dict[str, float]:
    return dict(zip(fixture["control_names"], r.solution_w))


def assert_matches_r_levels(fixture: dict, label: str, r: SynthResult) -> None:
    """|dW| <= 1e-10; relative loss_v and gaps (on the outcome scale) within 1e-7."""
    run = fixture["runs"][label]
    outcome_scale = np.max(np.abs(fixture["Y0plot"]))

    assert np.max(np.abs(r.solution_w - run["solution_w"])) <= 1e-10
    assert abs(r.loss_v - run["loss_v"]) <= 1e-7 * run["loss_v"]
    assert np.max(np.abs(r.gap - run["gap"])) <= 1e-7 * outcome_scale


def test_thesis_default_optim_exact(load_fixture, run_rdefault):
    run = load_fixture("thesis_default_optim")["runs"]["default"]
    r = run_rdefault("thesis_default_optim")

    assert np.max(np.abs(r.solution_w - run["solution_w"])) <= 1e-12
    assert r.method == "Nelder-Mead"


@pytest.mark.parametrize("case", ["prop99", "germany_main"])
def test_rdefault_nelder_mead_runs(case, load_fixture):
    # Nelder-Mead decides both searches in R's record, and its runs, unlike the
    # BFGS runs, hold under 1-ulp LAPACK noise.
    fixture = load_fixture(case)
    run = fixture["runs"]["default"]
    ipop = fixture["spec"]["ipop"] or {}
    X0s, X1s = scale_predictors(fixture["X0"], fixture["X1"])
    Z0, Z1 = fixture["Z0"], fixture["Z1"].reshape(-1)

    def fn(v):
        return fn_v(v, X0s, X1s, Z0, Z1, **ipop)

    k = X0s.shape[0]
    starts = {
        "equal_weights": np.full(k, 1.0 / k),
        "regression": regression_start(X0s, X1s, Z0, Z1),
    }
    runs = {label: optim(start, fn, "Nelder-Mead") for label, start in starts.items()}

    for label, nm in runs.items():
        table = run["optimx"][label]
        r_value = table["value"][table["method"].index("Nelder-Mead")]
        assert abs(nm.value - r_value) <= 1e-7 * r_value, label
    best = min(runs.values(), key=lambda nm: nm.value)
    W = solve_w(normalize_v(best.par), X0s, X1s, **ipop)
    assert np.max(np.abs(W - run["solution_w"])) <= 1e-10


@pytest.mark.parametrize("case", ["prop99", "germany_main"])
def test_rdefault_published_cases(case, load_fixture, run_rdefault):
    r = run_rdefault(case)
    if r.method != "Nelder-Mead":
        assert BFGS_WARNING in r.warnings
        pytest.xfail("BFGS-decided on this BLAS")
    assert_matches_r_levels(load_fixture(case), "default", r)


def test_prop99_near_published_weights(load_fixture, run_rdefault):
    # Ruling R13. R's default gives Utah .343, Nevada .236, Montana .182,
    # Colorado .175 and Connecticut .062; test_rdefault_published_cases holds the
    # port to those. ADH (2010) published .334/.234/.199/.164/.069 from their own
    # implementation (different optimiser and starts), so equality is not
    # expected, only the same five donors at nearby weights.
    published = {
        "Utah": 0.334,
        "Nevada": 0.234,
        "Montana": 0.199,
        "Colorado": 0.164,
        "Connecticut": 0.069,
    }
    w = weights(load_fixture("prop99"), run_rdefault("prop99"))

    assert set(sorted(w, key=w.get, reverse=True)[:5]) == set(published)
    for donor, weight in published.items():
        assert abs(w[donor] - weight) <= 0.02


def test_basque_rdefault(load_fixture, run_rdefault):
    # Ruling R20: BFGS decides Basque, so only what survives rounding is asserted.
    r = run_rdefault("basque")
    w = weights(load_fixture("basque"), r)

    assert r.method == "BFGS"
    assert any("BFGS-decided" in warning for warning in r.warnings)
    assert sorted(w, key=w.get, reverse=True)[:2] == [
        "Cataluna",
        "Madrid (Comunidad De)",
    ]
    assert w["Cataluna"] == pytest.approx(0.8508, abs=0.01)
    assert w["Madrid (Comunidad De)"] == pytest.approx(0.1492, abs=0.01)


@pytest.mark.xfail(
    strict=False,
    raises=AssertionError,
    reason="BFGS path follows rounding noise (regression start cond ~1.6e12)",
)
def test_basque_rdefault_matches_r(load_fixture, run_rdefault):
    # Divergence sentinel (spec §6A): 5.2e-5 on Accelerate, where R's own start
    # gives 4.6e-5 and a 1e-12 nudge to it anything from 1.4e-7 to 3.6e-3.
    run = load_fixture("basque")["runs"]["default"]
    r = run_rdefault("basque")

    assert np.max(np.abs(r.solution_w - run["solution_w"])) <= 5e-5


@pytest.mark.xfail(
    strict=False, raises=AssertionError, reason="BFGS path depends on BLAS build"
)
def test_germany_train_rdefault_matches_r(load_fixture, run_rdefault):
    # Known miss: |dW| 1.1e-4 on Accelerate (this port).
    fixture = load_fixture("germany_train")
    assert_matches_r_levels(fixture, "default_adhipop", run_rdefault("germany_train"))


# No R-default assertion exists for the window_2014 thesis case: R ran it only
# with optimx "All".


def test_all_raises(load_fixture):
    fixture = load_fixture("thesis_main")
    script = "reproduction/r/thesis_as_published.R"
    with pytest.raises(NotImplementedError, match=script):
        synth(**{name: fixture[name] for name in MATRICES}, optimizer="All")


def test_robust_mode_absent(load_fixture):
    fixture = load_fixture("thesis_main")
    with pytest.raises(ValueError, match="R-default"):
        synth(**{name: fixture[name] for name in MATRICES}, optimizer="robust")
