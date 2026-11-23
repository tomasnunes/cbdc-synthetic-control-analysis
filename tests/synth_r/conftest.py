# SPDX-License-Identifier: GPL-2.0-only
"""Shared fixtures for the Synth port tests."""

from __future__ import annotations

import dataclasses
import functools

import pandas as pd
import pytest

from cbdc_scm import paths, specs
from cbdc_scm.scm.synth_r.rnum import read_csv_like_r


@functools.cache
def _frame(rel: str) -> pd.DataFrame:
    return read_csv_like_r(paths.REPO / rel)


@pytest.fixture(scope="session")
def case_dataprep():
    """``case_dataprep(name, **changes)``: ``dataprep`` for a case of specs.json.

    The case's CSV is read as R's ``read.csv`` reads it; keyword ``changes``
    replace fields of the case (``CaseSpec``).
    """
    cases = specs.load()

    def build(name: str, **changes):
        case = dataclasses.replace(cases[name], **changes)
        return specs.case_dataprep(_frame(case.data), case)

    return build
