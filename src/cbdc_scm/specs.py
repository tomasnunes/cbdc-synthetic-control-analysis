# SPDX-License-Identifier: GPL-2.0-only
"""Case specifications shared by the R and Python runners.

``reproduction/specs.json`` is the single source for both languages: R reads
it with ``jsonlite::fromJSON(simplifyVector = FALSE)``, Python with
:func:`load`, so both build the same ``Synth::dataprep`` call on the same CSV.
A case holds the ``dataprep`` arguments (``predictors.op`` is always
``"mean"``) and the labels of the ``synth()`` runs recorded for it:

- ``All``: ``optimxmethod = "All"``;
- ``default``: Synth's default V search;
- ``default_adhipop``: the default search with the case's ``ipop`` settings
  as ``Margin.ipop``, ``Sigf.ipop`` and ``Bound.ipop``;
- ``customV_from_train``: ``custom.v`` set to the V of the ``germany_train``
  ``default_adhipop`` run.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import NamedTuple

from cbdc_scm import paths

SPECS_JSON = paths.REPO / "reproduction" / "specs.json"


class SpecialPredictor(NamedTuple):
    """One ``special.predictors`` entry, R's ``list(variable, years, op)``."""

    variable: str
    years: list[int]
    op: str


@dataclass(frozen=True)
class CaseSpec:
    """The ``dataprep`` arguments and run labels of one case.

    ``data`` is a path relative to the repository root.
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


def load() -> dict[str, CaseSpec]:
    """Return every case in ``reproduction/specs.json``, keyed by name, in file order."""
    cases = {}
    for entry in json.loads(SPECS_JSON.read_text())["cases"]:
        special = [SpecialPredictor(*sp) for sp in entry["special_predictors"]]
        cases[entry["name"]] = CaseSpec(**{**entry, "special_predictors": special})
    return cases
