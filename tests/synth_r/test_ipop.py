# SPDX-License-Identifier: GPL-2.0-only
"""The ``kernlab::ipop`` port: R's inner solve at R's V, and R's singularity check."""

from __future__ import annotations

import numpy as np
import pytest

from cbdc_scm import paths
from cbdc_scm.scm import hexio
from cbdc_scm.scm.simplex import simplex_lsq
from cbdc_scm.scm.synth_r.ipop import _dgemv, ipop, ipop_synth


def synth_arguments(J: int) -> dict:
    """ipop()'s other arguments, as synth() passes them with its defaults."""
    return {
        "A": np.ones((1, J)),
        "b": 1.0,
        "l": np.zeros(J),
        "u": np.ones(J),
        "r": 0.0,
        "sigf": 5,
        "maxiter": 1000,
        "margin": 5e-4,
        "bound": 10.0,
    }


def test_ipop_vs_exact_sentinel():
    # LOO-13 at R's V: the ipop port matches R, while the exact simplex QP lands
    # 2.6e-4 away, because ipop stops at 5 significant figures of the objective.
    fixture = hexio.load(paths.FIXTURES / "thesis_loo_13.json")
    run = fixture["runs"]["All"]
    v = np.asarray(run["solution_v"])
    w_r = np.asarray(run["solution_w"])
    X0s, X1s = fixture["X0_scaled"], fixture["X1_scaled"].reshape(-1)
    J = X0s.shape[1]

    # The inner QP as synth() passes it to ipop().
    H = (X0s.T * v) @ X0s
    c = -((X1s * v) @ X0s)
    res = ipop(c, H, **synth_arguments(J))
    exact = simplex_lsq(np.sqrt(v)[:, None] * X0s, np.sqrt(v) * X1s)

    assert np.max(np.abs(res.primal - w_r)) <= 1e-12
    assert np.max(np.abs(exact.w - w_r)) > 1e-4


def test_singular_raises():
    # H = 1e20 u u' has rank 1 and dwarfs the identity ipop adds, so ipop's first
    # KKT matrix is singular up to rounding. R's solve() stops here with "system
    # is computationally singular" (R 4.3.3: reciprocal condition number 4.6e-21).
    u = np.array([0.3, 0.5, 0.7, 0.9])
    H = 1e20 * np.outer(u, u)
    J = len(u)
    c = np.zeros(J)

    with pytest.raises(np.linalg.LinAlgError, match="computationally singular"):
        ipop(c, H, **synth_arguments(J))
    with pytest.raises(np.linalg.LinAlgError, match="computationally singular"):
        ipop_synth(c, H)


def test_nan_duality_gap_raises():
    # R's `if (sigfig >= sigf)` stops on a NaN gap ("missing value where
    # TRUE/FALSE needed"), so optimx records the method as failed (badval)
    # instead of running maxiter iterations of NaN.
    J = 3
    c = np.array([np.nan, 0.0, 0.0])

    with pytest.raises(FloatingPointError, match="NaN"):
        ipop(c, np.eye(J), **synth_arguments(J))
    with pytest.raises(FloatingPointError, match="NaN"):
        ipop_synth(c, np.eye(J))


def test_dgemv_adds_left_to_right():
    # Reference BLAS dgemv adds the columns in order, so each 1e-16 is lost
    # against the 1.0 already in y; numpy's pairwise np.sum keeps them
    # (1.0000000000000007). ipop's fixed-V results depend on this order.
    x = np.array([1.0] + [1e-16] * 8)
    assert _dgemv(np.ones((1, 9)), x)[0] == 1.0
