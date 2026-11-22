# SPDX-License-Identifier: GPL-2.0-only
"""``degenerate_predictors`` flags the thesis predictors and none of Basque's."""

from __future__ import annotations

from cbdc_scm.scm.synth_r.degeneracy import degenerate_predictors


def test_degeneracy_flags_thesis_not_basque(case_dataprep):
    thesis = case_dataprep("thesis_main")
    assert len(thesis.predictor_names) == 9
    assert degenerate_predictors(thesis) == thesis.predictor_names

    assert degenerate_predictors(case_dataprep("basque")) == []
