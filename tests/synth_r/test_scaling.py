# SPDX-License-Identifier: GPL-2.0-only
"""``scale_predictors`` reproduces ``synth()``'s predictor scaling bit for bit."""

from __future__ import annotations

import math
import re

import pytest

from cbdc_scm import paths
from cbdc_scm.scm import hexio
from cbdc_scm.scm.synth_r.rnum import r_var
from cbdc_scm.scm.synth_r.scaling import scale_predictors

# synth()'s error for a predictor that is constant across the controls.
R_ZERO_VARIANCE = (
    "At least one predictor in X0 has no variation across control units. "
    "Please remove this predictor."
)


def load(name: str) -> dict:
    return hexio.load(paths.FIXTURES / f"{name}.json")


@pytest.mark.parametrize(
    "case", ["thesis_main", "basque", "prop99", "germany_train", "germany_main"]
)
def test_scaling_bit_identical(case):
    fixture = load(case)

    X0s, X1s = scale_predictors(fixture["X0"], fixture["X1"])

    assert X0s.shape == fixture["X0_scaled"].shape
    assert X0s.tobytes() == fixture["X0_scaled"].tobytes()
    assert X1s.tobytes() == fixture["X1_scaled"].reshape(-1).tobytes()


def test_zero_variance_raises():
    fixture = load("thesis_main")
    X0 = fixture["X0"].copy()
    X0[2, :] = 0.5  # constant across the controls; X1[2] still differs, as in R
    with pytest.raises(ValueError, match=re.escape(R_ZERO_VARIANCE)):
        scale_predictors(X0, fixture["X1"])


def test_r_var_of_fewer_than_two_values_is_nan():
    # R's var() of one value is NA (a one-control scale_predictors call).
    assert math.isnan(r_var([0.5]))
    assert math.isnan(r_var([]))
