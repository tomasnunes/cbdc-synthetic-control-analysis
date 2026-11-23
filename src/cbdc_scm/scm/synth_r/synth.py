# SPDX-License-Identifier: GPL-2.0-only
# Synth 1.1-8:
#   Copyright (C) Jens Hainmueller and Alexis Diamond
# optimx 2023-10.21:
#   Copyright (C) John C. Nash and Ravi Varadhan
# Python translation, modified 2026. Copyright (C) 2026 Tomás Nunes.
# Ported from Synth 1.1-8: R/synth.R (the custom.v path, the default V search,
# and the W, loss.w and loss.v that follow), R/fn.V.R and collect.optimx(); and
# from optimx 2023-10.21: optimx.run() (the value of a method that fails).
"""R ``Synth``'s ``synth()``: W, the losses and the gaps at a given V, or at the
V its default search finds.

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

Without ``custom.v``, Synth searches V by minimising ``loss.v`` (``fn.V``) with
its default ``optimxmethod = c("Nelder-Mead", "BFGS")``: optimx runs R's
``optim()`` (:mod:`.roptim`) with each method from equal weights, then from a
regression start, keeping the lower value. That search exists here only to
prove the port: nested-V results always come from R.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .dataprep import DataPrep
from .ipop import _solve, ipop_synth
from .rnum import r_sum
from .roptim import OptimResult, optim
from .scaling import scale_predictors

# synth()'s defaults: Margin.ipop = 5e-04, Sigf.ipop = 5, Bound.ipop = 10.
MARGIN_IPOP = 5e-4
SIGF_IPOP = 5
BOUND_IPOP = 10.0

OPTIMX_METHODS = ("Nelder-Mead", "BFGS")  # synth()'s default optimxmethod
BADVAL = 0.5 * np.finfo(float).max  # optimx's control$badval, a failed method's value
BFGS_WARNING = "BFGS-decided: may diverge from R in the last bits"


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


def fn_v(
    variables_v, X0s, X1s, Z0, Z1, margin=MARGIN_IPOP, sigf=SIGF_IPOP, bound=BOUND_IPOP
) -> float:
    """``fn.V``: ``loss.v`` at the W that ``V = abs(v) / sum(abs(v))`` gives."""
    W = solve_w(normalize_v(variables_v), X0s, X1s, margin, sigf, bound)
    return loss_v_of_w(W, Z0, Z1)


def regression_start(X0s, X1s, Z0, Z1) -> np.ndarray | None:
    """``synth()``'s second start SV2, or ``None`` where R's ``try(solve(...))`` fails.

    ``Xall <- cbind(1, t(cbind(X1.scaled, X0.scaled)))``,
    ``Zall <- cbind(Z1, Z0)``,
    ``Beta <- solve(t(Xall) %*% Xall) %*% t(Xall) %*% t(Zall)``, and SV2 is
    ``diag(Beta[-1, ] %*% t(Beta[-1, ]))`` divided by its sum.
    """
    Xall = np.column_stack([X1s, X0s]).T
    Xall = np.column_stack([np.ones(Xall.shape[0]), Xall])
    Zall = np.column_stack([Z1, Z0])
    try:
        inverse = _solve(Xall.T @ Xall, np.eye(Xall.shape[1]))
    except np.linalg.LinAlgError:
        return None
    Beta = (inverse @ Xall.T @ Zall.T)[1:]
    SV2 = np.diag(Beta @ Beta.T)
    return SV2 / r_sum(SV2)


def _optimx(fn, start) -> OptimResult:
    """``optimx(start, fn, method = OPTIMX_METHODS)``, then ``collect.optimx(, "min")``.

    A method that stops with an error gets optimx's ``badval``. The minimum is
    taken by a stable sort, so the first of equal values wins.
    """
    runs = []
    for method in OPTIMX_METHODS:
        try:
            runs.append(optim(start, fn, method))
        except (np.linalg.LinAlgError, FloatingPointError):
            failed = np.full(len(start), np.nan)
            runs.append(OptimResult(method, failed, BADVAL, None, None, 9999))
    return min(runs, key=lambda run: run.value)


def r_default_search(
    X0s, X1s, Z0, Z1, margin=MARGIN_IPOP, sigf=SIGF_IPOP, bound=BOUND_IPOP
) -> OptimResult:
    """Synth's default V search: the optimx winner from SV1, then from SV2.

    SV1 is equal weights and SV2 the :func:`regression_start`; when ``solve()``
    fails, only SV1 runs. As in R (``if (rgV.optim.1$value <
    rgV.optim.2$value)``), SV1's winner is kept only if strictly lower.
    """

    def fn(v):
        return fn_v(v, X0s, X1s, Z0, Z1, margin, sigf, bound)

    k = X0s.shape[0]
    best = _optimx(fn, np.full(k, 1.0 / k))
    sv2 = regression_start(X0s, X1s, Z0, Z1)
    if sv2 is not None:
        second = _optimx(fn, sv2)
        if not best.value < second.value:
            best = second
    return best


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
    """R ``synth()``: W, ``loss.v`` and ``loss.w`` at ``custom_v`` or at the V
    that ``optimizer="R-default"`` finds.

    The matrices come from ``dp`` or from the keyword arguments. ``synthetic``
    (``Y0plot W``) and ``gap`` (``Y1plot - Y0plot W``) need Y1plot and Y0plot.
    ``margin_ipop``, ``sigf_ipop`` and ``bound_ipop`` are R's ``Margin.ipop``,
    ``Sigf.ipop`` and ``Bound.ipop``.

    As in R, V is ``abs(custom_v) / sum(custom_v)`` (the sum has no abs()), and
    ``optimizer`` plays no part once ``custom_v`` is given. Otherwise
    ``optimizer="R-default"`` runs :func:`r_default_search`, and
    ``method`` names the winning optim method. A BFGS winner adds
    :data:`BFGS_WARNING`: BFGS's line search amplifies the last bits that the
    BLAS build leaves in ``fn.V``, so it can end away from R's point.
    ``optimizer="All"`` (optimx's every method) is not ported: those results
    come from R.
    """
    if custom_v is None and optimizer != "R-default":
        if optimizer == "All":
            raise NotImplementedError(
                'optimx "All" is not ported; its results come from R: '
                "reproduction/r/thesis_as_published.R"
            )
        raise ValueError("synth() needs custom_v or optimizer='R-default'")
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

    warnings = []
    if custom_v is None:
        best = r_default_search(X0s, X1s, Z0, Z1, margin_ipop, sigf_ipop, bound_ipop)
        V = normalize_v(best.par)
        method = best.method
        if method == "BFGS":
            warnings.append(BFGS_WARNING)
    else:
        custom_v = np.asarray(custom_v, dtype=float)
        if custom_v.size != X0.shape[0]:
            raise ValueError("custom.V misspecified: length(custom.V) != nrow(X1)")
        V = np.abs(custom_v) / r_sum(custom_v)
        method = "custom_v"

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
        method=method,
        warnings=warnings,
    )
