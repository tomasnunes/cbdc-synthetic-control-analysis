# SPDX-License-Identifier: GPL-2.0-only
"""The outcome-only estimator against independent R solvers (``make
crosscheck-r``): quadprog on the thesis fits and the canonical cases, and
augsynth on the thesis main fit."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from cbdc_scm import paths, specs
from cbdc_scm.scm.outcome_only import fit_outcome_only
from cbdc_scm.thesis import FIT_YEARS, POST_YEARS, TREATED, outcomes

THESIS = pd.read_csv(paths.THESIS_CSV)
Y = outcomes(THESIS)  # Y_raw
DONORS = [c for c in THESIS["country"].unique() if c != TREATED]
CANONICAL = {"basque": "basque", "prop99": "prop99", "germany": "germany_main"}
# The ridge eps = 1e-12 * mean(diag(D)) biases quadprog's solution, and D's
# condition number of about 1e12 amplifies it: differences reach 4.3e-10.
QUADPROG_TOL = 1e-9


def post_years(plot_years, fit_years) -> list[int]:
    return [y for y in plot_years if y > max(fit_years)]


def test_quadprog_agreement(load_fixture):
    fx = load_fixture("crosscheck_quadprog")
    expected = {"main", "window_2014", *(f"placebo_{u}" for u in DONORS)}
    assert set(fx["runs"]) == expected
    for name, run in fx["runs"].items():
        assert run["demean_years"] == run["fit_years"], name  # re-demeaned per window
        fit = fit_outcome_only(
            Y,
            run["treated"],
            run["donors"],
            run["fit_years"],
            post_years(run["plot_years"], run["fit_years"]),
        )
        w = pd.Series(run["w"], index=run["donors"])
        assert np.max(np.abs(fit.w - w)) <= QUADPROG_TOL, name
        synthetic = fit.synthetic.loc[run["plot_years"]].to_numpy()
        assert np.max(np.abs(synthetic - run["synthetic"])) <= QUADPROG_TOL, name


def test_canonical_outcome_only_vs_quadprog(load_fixture):
    cases = specs.load()
    for name, case_name in CANONICAL.items():
        fx = load_fixture(f"crosscheck_quadprog_{name}")
        case = cases[case_name]
        assert fx["case"] == case_name
        assert fx["fit_years"] == case.optimize  # demeaned over the case's pre-period
        data = pd.read_csv(paths.REPO / case.data)
        Y_case = data.pivot(
            index=case.time_variable, columns=case.unit_variable, values=case.dependent
        )
        fit = fit_outcome_only(
            Y_case,
            case.treated,
            case.controls,
            case.optimize,
            post_years(case.plot, case.optimize),
        )
        run = fx["runs"]["quadprog"]
        w = pd.Series(run["w"], index=fx["donors"])
        assert np.max(np.abs(fit.w - w)) <= QUADPROG_TOL, name


def test_second_solver_agreement(load_fixture):
    fx = load_fixture("crosscheck_augsynth")
    assert re.fullmatch(r"[0-9a-f]{40}", fx["github_sha"])
    run = fx["runs"]["main"]
    main = fit_outcome_only(Y, TREATED, DONORS, FIT_YEARS, POST_YEARS)
    w = pd.Series(run["w"], index=run["donors"])
    assert set(w.index) == set(DONORS)
    assert np.max(np.abs(main.w - w)) <= 1e-5
