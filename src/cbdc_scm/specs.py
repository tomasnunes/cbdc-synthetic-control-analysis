# SPDX-License-Identifier: GPL-2.0-only
"""Case specifications shared by the R and Python runners.

``reproduction/specs.json`` is the single source for both languages: R reads
it with ``jsonlite::fromJSON(simplifyVector = FALSE)``, Python with
:func:`load`, so both build the same ``Synth::dataprep`` call on the same CSV.
A case holds the ``dataprep`` arguments (``predictors.op`` is always
``"mean"``; :func:`case_dataprep` makes the call) and the labels of the
``synth()`` runs recorded for it:

- ``All``: ``optimxmethod = "All"``;
- ``default``: Synth's default V search;
- ``default_adhipop``: the default search with the case's ``ipop`` settings
  as ``Margin.ipop``, ``Sigf.ipop`` and ``Bound.ipop``;
- ``customV_from_train``: ``custom.v`` set to the V of the ``germany_train``
  ``default_adhipop`` run.

A case with ``demean`` (years) re-demeans its dependent variable and
predictors before ``dataprep`` (:func:`redemeaned`); the CSV is not changed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import NamedTuple

import pandas as pd

from cbdc_scm import paths
from cbdc_scm.scm.synth_r.dataprep import DataPrep, dataprep
from cbdc_scm.scm.synth_r.rnum import r_mean

SPECS_JSON = paths.REPO / "reproduction" / "specs.json"


class SpecialPredictor(NamedTuple):
    """One ``special.predictors`` entry, R's ``list(variable, years, op)``."""

    variable: str
    years: list[int]
    op: str


@dataclass(frozen=True)
class CaseSpec:
    """The ``dataprep`` arguments and run labels of one case.

    ``data`` is a path relative to the repository root. ``specs.json`` gives
    ``demean`` only for the cases that use it.
    """

    name: str
    data: str
    predictors: list[str]
    special_predictors: list[SpecialPredictor]
    dependent: str
    unit_variable: str
    unit_names_variable: str
    time_variable: str
    treated: int
    controls: list[int]
    prior: list[int]
    optimize: list[int]
    plot: list[int]
    runs: list[str]
    ipop: dict[str, float] | None
    demean: list[int] | None = None


def load() -> dict[str, CaseSpec]:
    """Return every case in ``reproduction/specs.json``, keyed by name, in file order."""
    cases = {}
    for entry in json.loads(SPECS_JSON.read_text())["cases"]:
        special = [SpecialPredictor(*sp) for sp in entry["special_predictors"]]
        cases[entry["name"]] = CaseSpec(**{**entry, "special_predictors": special})
    return cases


def redemeaned(frame: pd.DataFrame, case: CaseSpec) -> pd.DataFrame:
    """``frame`` with the case's dependent variable and predictors re-demeaned
    over ``case.demean``: each unit's series minus its mean over those years,
    missing years skipped, with R's ``mean`` (``read_case_data()`` in
    ``reproduction/r/common.R``)."""
    out = frame.copy()
    for column in (case.dependent, *case.predictors):
        for _, unit in frame.groupby(case.unit_variable):
            window = unit.loc[unit[case.time_variable].isin(case.demean), column]
            out.loc[unit.index, column] = unit[column] - r_mean(window)
    return out


def case_dataprep(frame: pd.DataFrame, case: CaseSpec) -> DataPrep:
    """The port's ``dataprep`` of ``case`` on ``frame``, called as R calls it."""
    if case.demean is not None:
        frame = redemeaned(frame, case)
    return dataprep(
        frame,
        predictors=case.predictors,
        predictors_op="mean",
        special_predictors=case.special_predictors or None,
        dependent=case.dependent,
        unit_variable=case.unit_variable,
        time_variable=case.time_variable,
        treatment_identifier=case.treated,
        controls_identifier=case.controls,
        time_predictors_prior=case.prior,
        time_optimize_ssr=case.optimize,
        time_plot=case.plot,
        unit_names_variable=case.unit_names_variable,
    )
