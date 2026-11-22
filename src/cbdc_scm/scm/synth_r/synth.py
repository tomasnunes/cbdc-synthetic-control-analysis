# SPDX-License-Identifier: GPL-2.0-only
# Ported from Synth 1.1-8: R/synth.R (the custom.v path and the W, loss.w and
# loss.v that follow it) and R/fn.V.R (the V normalisation).
"""R ``Synth``'s ``synth()`` at a given V: W, the losses and the gaps.

Notation (Abadie & Gardeazabal 2003; Abadie, Diamond & Hainmueller 2010):

- X1 (k) and X0 (k x J): treated and control predictors, scaled as in
  :func:`.scaling.scale_predictors`;
- Z1 (T0) and Z0 (T0 x J): the pre-period outcomes of the outer loss;
- V: diagonal predictor weights that sum to 1; W: donor weights on the simplex.

For a given V, W minimises ``(X1 - X0 W)' V (X1 - X0 W)``, solved by
:func:`.ipop.ipop_synth` with Synth's ``Margin.ipop``, ``Sigf.ipop`` and
``Bound.ipop``. ``loss.w`` is that objective at W and ``loss.v`` is
``|Z1 - Z0 W|^2 / T0``.

V is normalised by R's ``sum()``, which adds left to right
(:func:`.rnum.r_sum`); ``np.sum`` (pairwise) and ``math.fsum`` (exact) give
other bits.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .dataprep import DataPrep
from .ipop import ipop_synth
from .rnum import r_sum
from .scaling import scale_predictors

# synth()'s defaults: Margin.ipop = 5e-04, Sigf.ipop = 5, Bound.ipop = 10.
MARGIN_IPOP = 5e-4
SIGF_IPOP = 5
BOUND_IPOP = 10.0


@dataclass
class SynthResult:
    solution_w: np.ndarray
    solution_v: np.ndarray
    loss_v: float
    loss_w: float
    synthetic: np.ndarray | None
    gap: np.ndarray | None
    predictor_names: list[str] | None
    control_ids: list[int] | None
    plot_years: list[int] | None
    method: str
    warnings: list[str] = field(default_factory=list)


def normalize_v(variables_v) -> np.ndarray:
    """``abs(v) / sum(abs(v))``, as ``fn.V`` and ``synth()`` normalise a V."""
    a = np.abs(np.asarray(variables_v, dtype=float))
    return a / r_sum(a)


def solve_w(
    V, X0s, X1s, margin=MARGIN_IPOP, sigf=SIGF_IPOP, bound=BOUND_IPOP
) -> np.ndarray:
    """W at V, from the inner QP exactly as ``synth()`` hands it to ``ipop()``.

    ``H <- t(X0.scaled) %*% V %*% X0.scaled`` and
    ``c <- -1 * c(t(X1.scaled) %*% V %*% X0.scaled)``, with ``A = t(rep(1, J))``,
    ``b = 1``, ``l = 0``, ``u = 1``, ``r = 0`` and ``maxiter = 1000``. R
    multiplies by V first, and so does this.
    """
    V = np.asarray(V, dtype=float)
    H = (X0s.T * V) @ X0s
    c = -((X1s * V) @ X0s)
    return ipop_synth(c, H, sigf=sigf, maxiter=1000, margin=margin, bound=bound)


def loss_w_of_w(W, V, X0s, X1s) -> float:
    """``t(X1.scaled - X0.scaled %*% W) %*% V %*% (X1.scaled - X0.scaled %*% W)``."""
    e = X1s - X0s @ W
    return float((e * V) @ e)


def loss_v_of_w(W, Z0, Z1) -> float:
    """``t(Z1 - Z0 %*% W) %*% (Z1 - Z0 %*% W) / nrow(Z0)``."""
    e = Z1 - Z0 @ W
    return float(e @ e) / Z0.shape[0]


def synth(
    dp: DataPrep | None = None,
    *,
    X1=None,
    X0=None,
    Z1=None,
    Z0=None,
    Y1plot=None,
    Y0plot=None,
    custom_v=None,
    optimizer: str | None = None,
    margin_ipop=MARGIN_IPOP,
    sigf_ipop=SIGF_IPOP,
    bound_ipop=BOUND_IPOP,
) -> SynthResult:
    """R ``synth()`` with ``custom.v``: W, ``loss.v`` and ``loss.w`` at that V.

    The matrices come from ``dp`` or from the keyword arguments. ``synthetic``
    (``Y0plot W``) and ``gap`` (``Y1plot - Y0plot W``) need Y1plot and Y0plot.
    ``margin_ipop``, ``sigf_ipop`` and ``bound_ipop`` are R's ``Margin.ipop``,
    ``Sigf.ipop`` and ``Bound.ipop``.

    As in R, V is ``abs(custom_v) / sum(custom_v)`` (the sum has no abs()), and
    ``optimizer`` plays no part once ``custom_v`` is given.
    """
    if custom_v is None:
        raise ValueError("custom_v is required")
    names = ids = years = None
    if dp is not None:
        X1, X0, Z1, Z0, Y1plot, Y0plot = (
            dp.X1,
            dp.X0,
            dp.Z1,
            dp.Z0,
            dp.Y1plot,
            dp.Y0plot,
        )
        names, ids, years = dp.predictor_names, dp.control_ids, dp.plot_years
    X0 = np.asarray(X0, dtype=float)
    Z0 = np.asarray(Z0, dtype=float)
    Z1 = np.asarray(Z1, dtype=float).reshape(-1)
    X0s, X1s = scale_predictors(X0, X1)

    custom_v = np.asarray(custom_v, dtype=float)
    if custom_v.size != X0.shape[0]:
        raise ValueError("custom.V misspecified: length(custom.V) != nrow(X1)")
    V = np.abs(custom_v) / r_sum(custom_v)

    W = solve_w(V, X0s, X1s, margin_ipop, sigf_ipop, bound_ipop)
    synthetic = gap = None
    if Y0plot is not None and Y1plot is not None:
        synthetic = np.asarray(Y0plot, dtype=float) @ W
        gap = np.asarray(Y1plot, dtype=float).reshape(-1) - synthetic
    return SynthResult(
        solution_w=W,
        solution_v=V,
        loss_v=loss_v_of_w(W, Z0, Z1),
        loss_w=loss_w_of_w(W, V, X0s, X1s),
        synthetic=synthetic,
        gap=gap,
        predictor_names=names,
        control_ids=ids,
        plot_years=years,
        method="custom_v",
    )
