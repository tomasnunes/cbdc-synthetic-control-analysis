# SPDX-License-Identifier: GPL-2.0-only
# Synth 1.1-8:
#   Copyright (C) Jens Hainmueller and Alexis Diamond
# Python translation, modified 2026. Copyright (C) 2026 Tomás Nunes.
# Ported from Synth 1.1-8: R/synth.R (the zero-variance check and the predictor
# scaling at the top of synth()).
"""``synth()``'s predictor scaling.

``synth()`` refuses a predictor that is constant across the controls, then
divides each predictor row of ``cbind(X0, X1)`` by its sample SD across the J
controls and the treated unit::

    divisor <- sqrt(apply(big.dataframe, 1, var))
    scaled.matrix <- t(t(big.dataframe) %*% (1/(divisor) * diag(...)))

The product with a diagonal matrix leaves ``x * (1/divisor)`` in each cell
(the zero terms add nothing), so this multiplies by the reciprocal rather than
dividing, to get R's exact doubles.
"""

from __future__ import annotations

import numpy as np

from .rnum import r_var

ZERO_VARIANCE_MESSAGE = (
    "At least one predictor in X0 has no variation across control units. "
    "Please remove this predictor."
)


def scale_predictors(X0, X1) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(X0.scaled, X1.scaled)`` as ``synth()`` computes them.

    ``X0`` is k x J and ``X1`` has k entries (a vector or a k x 1 matrix);
    ``X1.scaled`` is returned as a vector. Raises ``ValueError`` with R's
    message when a row of ``X0`` has zero variance (R tests ``sd`` over the
    controls only).
    """
    X0 = np.asarray(X0, dtype=float)
    X1 = np.asarray(X1, dtype=float).reshape(-1)
    if any(r_var(row) == 0.0 for row in X0):
        raise ValueError(ZERO_VARIANCE_MESSAGE)
    big = np.column_stack([X0, X1])
    divisor = np.sqrt([r_var(row) for row in big])
    scaled = big * (1.0 / divisor)[:, None]
    return scaled[:, :-1], scaled[:, -1]
