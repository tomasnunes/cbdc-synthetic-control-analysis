# SPDX-License-Identifier: GPL-2.0-only
"""The ``optim()`` ports follow R's Nelder-Mead and BFGS bit for bit on Rosenbrock."""

from __future__ import annotations

import numpy as np
import pytest

from cbdc_scm import paths
from cbdc_scm.scm import hexio
from cbdc_scm.scm.synth_r.rnum import r_sum
from cbdc_scm.scm.synth_r.roptim import REL_TOL, optim


def rosenbrock(x: np.ndarray) -> float:
    """``sum(100 * (x[-1] - x[-n]^2)^2 + (1 - x[-n])^2)``.

    R computes ``y^2`` as ``y * y``, as numpy's ``** 2`` does, and sums left to
    right.
    """
    head, tail = x[:-1], x[1:]
    return r_sum(100 * (tail - head**2) ** 2 + (1 - head) ** 2)


@pytest.mark.parametrize("n", [2, 4, 9])
def test_optim_bitwise_rosenbrock(n):
    fixture = hexio.load(paths.FIXTURES / f"rosenbrock_n{n}.json")
    # R ran optim()'s defaults, which are the ports' defaults.
    assert fixture["control"]["Nelder-Mead"]["reltol"] == REL_TOL
    assert fixture["control"]["BFGS"]["ndeps"] == [1e-3] * n

    for method in ("Nelder-Mead", "BFGS"):
        expected = fixture["runs"][method]
        r = optim(fixture["start"], rosenbrock, method)

        assert r.value.hex() == expected["value"].hex()
        assert r.par.tobytes() == np.asarray(expected["par"]).tobytes()
        assert r.fevals == expected["fevals"]
        assert r.gevals == expected["gevals"]
        assert r.convcode == expected["convergence"]


@pytest.mark.parametrize("method", ["Nelder-Mead", "BFGS"])
def test_non_finite_parameter_raises(method):
    # R's fminfn stops before calling fn; optimx then records badval.
    with pytest.raises(FloatingPointError, match="non-finite value supplied by optim"):
        optim([np.inf, 0.0], lambda p: 1.0, method)
