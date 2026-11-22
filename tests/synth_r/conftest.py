# SPDX-License-Identifier: GPL-2.0-only
"""Shared fixtures for the Synth port tests."""

from __future__ import annotations

import functools

import pandas as pd
import pytest

from cbdc_scm import paths, specs
from cbdc_scm.scm.synth_r.dataprep import dataprep
from cbdc_scm.scm.synth_r.rnum import read_csv_like_r


@functools.cache
def _frame(rel: str) -> pd.DataFrame:
    return read_csv_like_r(paths.REPO / rel)


@pytest.fixture(scope="session")
def case_dataprep():
    """``case_dataprep(name, **changes)``: ``dataprep`` for a case of specs.json.

    The case's CSV is read as R's ``read.csv`` reads it; keyword ``changes``
    replace the spec's ``dataprep`` arguments.
    """
    cases = specs.load()

    def build(name: str, **changes):
        case = cases[name]
        arguments = {
            "predictors": case.predictors,
            "predictors_op": "mean",
            "special_predictors": case.special_predictors or None,
            "dependent": case.dependent,
            "unit_variable": case.unit_variable,
            "time_variable": case.time_variable,
            "treatment_identifier": case.treated,
            "controls_identifier": case.controls,
            "time_predictors_prior": case.prior,
            "time_optimize_ssr": case.optimize,
            "time_plot": case.plot,
            "unit_names_variable": case.unit_names_variable,
        }
        return dataprep(_frame(case.data), **{**arguments, **changes})

    return build
