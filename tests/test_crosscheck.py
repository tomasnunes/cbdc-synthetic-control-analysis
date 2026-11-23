# SPDX-License-Identifier: GPL-2.0-only
"""The outcome-only estimator against independent R solvers (``make
crosscheck-r``): quadprog on the thesis fits and the canonical cases, and
augsynth on the thesis main fit."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from cbdc_scm import paths, specs
from cbdc_scm.scm import hexio
from cbdc_scm.scm.outcome_only import fit_outcome_only

THESIS = pd.read_csv(paths.THESIS_CSV)
Y = THESIS.pivot(index="year", columns="country", values="FIDR_PA")  # Y_raw
DONORS = [c for c in THESIS["country"].unique() if c != "BS"]
CANONICAL = {"basque": "basque", "prop99": "prop99", "germany": "germany_main"}
# R26: the spec's eps = 1e-12 mean diag D bias and quadprog on cond ~1e12 reach 4.3e-10.
QUADPROG_TOL = 1e-9


def load(name: str) -> dict:
    return hexio.load(paths.FIXTURES / f"{name}.json")


def post_years(plot_years, fit_years) -> list[int]:
    return [y for y in plot_years if y > max(fit_years)]


def test_quadprog_agreement():
    fx = load("crosscheck_quadprog")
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


def test_canonical_outcome_only_vs_quadprog():
    cases = specs.load()
    for name, case_name in CANONICAL.items():
        fx = load(f"crosscheck_quadprog_{name}")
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


def test_second_solver_agreement():
    fx = load("crosscheck_augsynth")
    assert re.fullmatch(r"[0-9a-f]{40}", fx["github_sha"])
    run = fx["runs"]["main"]
    main = fit_outcome_only(Y, "BS", DONORS, range(2010, 2021), range(2021, 2024))
    w = pd.Series(run["w"], index=run["donors"])
    assert set(w.index) == set(DONORS)
    assert np.max(np.abs(main.w - w)) <= 1e-5
