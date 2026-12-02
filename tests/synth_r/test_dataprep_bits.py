# SPDX-License-Identifier: GPL-2.0-only
"""``dataprep`` reproduces R ``Synth::dataprep`` bit for bit."""

from __future__ import annotations

import pytest

from cbdc_scm import paths
from cbdc_scm.scm import hexio
from cbdc_scm.specs import SpecialPredictor

MATRICES = ("X0", "X1", "Z0", "Z1", "Y0plot", "Y1plot")


@pytest.mark.parametrize(
    "case", ["thesis_main", "basque", "prop99", "germany_train", "germany_main"]
)
def test_dataprep_bit_identical(case, case_dataprep):
    want = hexio.load(paths.FIXTURES / f"dataprep_{case}.json")["runs"]["dataprep"]

    dp = case_dataprep(case)

    for field in MATRICES:
        got = getattr(dp, field)
        expected = want[field] if got.ndim == 2 else want[field].reshape(-1)
        assert got.shape == expected.shape, field
        assert got.tobytes() == expected.tobytes(), field
    assert dp.predictor_names == want["predictor_names"]
    assert dp.treated_id == want["treated_id"]
    assert dp.control_ids == want["control_ids"]
    assert dp.optimize_years == want["optimize_years"]
    assert dp.plot_years == want["plot_years"]
    assert dp.unit_names[dp.treated_id] == want["treated_name"]
    assert [dp.unit_names[c] for c in dp.control_ids] == want["control_names"]


def test_redemeaned_dataprep_bit_identical(case_dataprep, load_fixture):
    """The port re-demeans the 2014-2020 window's columns as R's record does."""
    want = load_fixture("thesis_window_2014_redemeaned")

    dp = case_dataprep("thesis_window_2014_redemeaned")

    for field in MATRICES:
        got = getattr(dp, field)
        expected = want[field] if got.ndim == 2 else want[field].reshape(-1)
        assert got.tobytes() == expected.tobytes(), field


def test_special_op_sd_not_implemented(case_dataprep):
    sd_of_gdp = SpecialPredictor("gdpcap", list(range(1960, 1970)), "sd")
    with pytest.raises(NotImplementedError, match="'sd'"):
        case_dataprep("basque", special_predictors=[sd_of_gdp])
