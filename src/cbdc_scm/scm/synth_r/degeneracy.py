# SPDX-License-Identifier: GPL-2.0-only
"""Flag predictors whose ``synth()`` scaling only magnifies rounding noise.

``synth()`` divides each predictor row by its cross-unit SD. When a row is zero
up to rounding (the thesis predictors are 2010-2020 means of series demeaned
over 2010-2020, so each is 0 in exact arithmetic), that division turns the
residue into O(1) numbers, and V and W are then set by floating-point noise.
"""

from __future__ import annotations

import math

import numpy as np

from .dataprep import DataPrep
from .rnum import r_var


def degenerate_predictors(dp: DataPrep, rel_tol: float = 1e-12) -> list[str]:
    """Names of the predictor rows of ``[X1 | X0]`` that are zero up to rounding.

    With ``s = max(1, max|Z0|, max|Z1|)``, row i is flagged when
    ``max_j |X[i, j]| <= rel_tol * s`` or its cross-unit SD (R's two-pass
    ``var``) is ``<= rel_tol * s``. X is unscaled.
    """
    scale = max(1.0, float(np.max(np.abs(dp.Z0))), float(np.max(np.abs(dp.Z1))))
    tol = rel_tol * scale
    X = np.column_stack([dp.X1, dp.X0])
    return [
        name
        for name, row in zip(dp.predictor_names, X, strict=True)
        if np.max(np.abs(row)) <= tol or math.sqrt(r_var(row)) <= tol
    ]
