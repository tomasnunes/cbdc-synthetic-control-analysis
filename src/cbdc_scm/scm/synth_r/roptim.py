# SPDX-License-Identifier: GPL-2.0-only
# R 4.3.3, src/appl/optim.c:
#   Copyright (C) 1999-2014 The R Core Team
# R 4.3.3, src/library/stats/src/optim.c:
#   Copyright (C) 1999-2017 The R Core Team
# Python translation, modified 2026. Copyright (C) 2026 Tomás Nunes.
# Ported from R 4.3.3: src/appl/optim.c (nmmin, vmmin) and
# src/library/stats/src/optim.c (optim()'s driver and fmingr's finite-difference
# gradient), with optim()'s default control as optimx 2023-10.21 passes it.
"""R's ``optim()`` Nelder-Mead and BFGS, as Synth's default V search runs them.

Synth calls ``optimx(..., method = c("Nelder-Mead", "BFGS"))``, and optimx
hands each method to ``stats::optim()`` with no gradient and optim's default
control:

- Nelder-Mead, ``nmmin``: ``alpha = 1``, ``beta = 0.5``, ``gamma = 2``,
  ``abstol = -Inf``, ``reltol = sqrt(.Machine$double.eps)``, ``maxit = 500``;
- BFGS, ``vmmin``: ``abstol = -Inf``, the same ``reltol``, ``maxit = 100``,
  and the gradient by central differences with ``ndeps = 1e-3``.

Both are transcriptions of R's C (Nash 1990, *Compact Numerical Methods for
Computers*, Algorithms 19 and 21), statement by statement and with R's names,
so that on the same objective they visit the same points and return R's bits.
``parscale`` and ``fnscale`` are 1, so optim's scaling changes no bits and is
left out.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

REL_TOL = math.sqrt(np.finfo(float).eps)  # optim's reltol default
BIG = 1.0e35  # optim.c: #define big 1.0e+35
STEPREDN = 0.2  # vmmin's line-search constants
ACCTOL = 0.0001
RELTEST = 10.0


@dataclass
class OptimResult:
    method: str
    par: np.ndarray
    value: float
    fevals: int | None  # None (NA) only in optimx's record of a failed method
    gevals: int | None  # None (NA) for Nelder-Mead, as in optim()'s counts
    convcode: int


def numgrad(fn: Callable, p, ndeps: float = 1e-3) -> np.ndarray:
    """``fmingr`` with no user gradient and no bounds: central differences."""
    p = np.array(p, dtype=float)
    df = np.empty_like(p)
    x = p.copy()
    for i in range(p.size):
        x[i] = p[i] + ndeps
        val1 = fn(x)
        x[i] = p[i] - ndeps
        val2 = fn(x)
        df[i] = (val1 - val2) / (2 * ndeps)
        if not math.isfinite(df[i]):
            raise FloatingPointError(f"non-finite finite-difference value [{i + 1}]")
        x[i] = p[i]
    return df


def nmmin(
    fn: Callable,
    Bvec,
    abstol: float = -math.inf,
    intol: float = REL_TOL,
    alpha: float = 1.0,
    bet: float = 0.5,
    gamm: float = 2.0,
    maxit: int = 500,
) -> tuple[np.ndarray, float, int, int]:
    """``nmmin()``: Nelder-Mead. Returns ``(X, Fmin, fail, fncount)``.

    ``P`` is optim.c's (n+1) x (n+2) simplex: rows 0..n-1 hold the vertices'
    coordinates, row n their function values, and column C the centroid. ``L``,
    ``H`` and ``C`` are 1-based, as in C.
    """
    Bvec = np.array(Bvec, dtype=float)
    n = Bvec.size
    if maxit <= 0:
        return Bvec.copy(), fn(Bvec), 0, 0
    fail = 0
    n1 = n + 1
    C = n + 2
    P = np.zeros((n1, n + 2))
    f = fn(Bvec)
    if not math.isfinite(f):
        raise FloatingPointError("function cannot be evaluated at initial parameters")
    funcount = 1
    convtol = intol * (abs(f) + intol)
    P[n1 - 1, 0] = f
    P[:n, 0] = Bvec
    L = 1
    size = 0.0
    step = 0.0
    for i in range(n):
        step = max(step, 0.1 * abs(Bvec[i]))
    if step == 0.0:
        step = 0.1
    for j in range(2, n1 + 1):
        P[:n, j - 1] = Bvec
        trystep = step
        while P[j - 2, j - 1] == Bvec[j - 2]:
            P[j - 2, j - 1] = Bvec[j - 2] + trystep
            trystep *= 10
        size += trystep
    oldsize = size
    calcvert = True
    while True:
        if calcvert:
            for j in range(n1):
                if j + 1 != L:
                    Bvec = P[:n, j].copy()
                    f = fn(Bvec)
                    if not math.isfinite(f):
                        f = BIG
                    funcount += 1
                    P[n1 - 1, j] = f
            calcvert = False

        VL = P[n1 - 1, L - 1]
        VH = VL
        H = L
        for j in range(1, n1 + 1):
            if j != L:
                f = P[n1 - 1, j - 1]
                if f < VL:
                    L = j
                    VL = f
                if f > VH:
                    H = j
                    VH = f

        if VH <= VL + convtol or VL <= abstol:
            break

        for i in range(n):
            temp = -P[i, H - 1]
            for j in range(n1):
                temp += P[i, j]
            P[i, C - 1] = temp / n
        Bvec = np.empty(n)
        for i in range(n):
            Bvec[i] = (1.0 + alpha) * P[i, C - 1] - alpha * P[i, H - 1]
        f = fn(Bvec)
        if not math.isfinite(f):
            f = BIG
        funcount += 1
        VR = f
        if VR < VL:  # reflection is the new best: try to extend
            P[n1 - 1, C - 1] = f
            for i in range(n):
                f = gamm * Bvec[i] + (1 - gamm) * P[i, C - 1]
                P[i, C - 1] = Bvec[i]
                Bvec[i] = f
            f = fn(Bvec)
            if not math.isfinite(f):
                f = BIG
            funcount += 1
            if f < VR:
                P[:n, H - 1] = Bvec
                P[n1 - 1, H - 1] = f
            else:
                P[:n, H - 1] = P[:n, C - 1]
                P[n1 - 1, H - 1] = VR
        else:  # reduction
            if VR < VH:
                P[:n, H - 1] = Bvec
                P[n1 - 1, H - 1] = VR
            for i in range(n):
                Bvec[i] = (1 - bet) * P[i, H - 1] + bet * P[i, C - 1]
            f = fn(Bvec)
            if not math.isfinite(f):
                f = BIG
            funcount += 1
            if f < P[n1 - 1, H - 1]:
                P[:n, H - 1] = Bvec
                P[n1 - 1, H - 1] = f
            elif VR >= VH:  # shrink towards the best vertex
                calcvert = True
                size = 0.0
                for j in range(n1):
                    if j + 1 != L:
                        for i in range(n):
                            P[i, j] = bet * (P[i, j] - P[i, L - 1]) + P[i, L - 1]
                            size += abs(P[i, j] - P[i, L - 1])
                if size < oldsize:
                    oldsize = size
                else:
                    fail = 10  # polytope size not decreased in shrink
                    break
        if funcount > maxit:
            break

    Fmin = P[n1 - 1, L - 1]
    X = P[:n, L - 1].copy()
    if funcount > maxit:
        fail = 1
    return X, Fmin, fail, funcount


def vmmin(
    fn: Callable,
    gr: Callable,
    b,
    maxit: int = 100,
    abstol: float = -math.inf,
    reltol: float = REL_TOL,
) -> tuple[np.ndarray, float, int, int, int]:
    """``vmmin()``: variable-metric BFGS with Nash's backtracking line search.

    Returns ``(b, Fmin, fail, fncount, grcount)``. Every parameter is free
    (optim's mask is all ones), and ``B`` holds the inverse Hessian in its
    lower triangle.
    """
    b = np.array(b, dtype=float)
    n = b.size
    if maxit <= 0:
        return b, fn(b), 0, 0, 0
    t = np.zeros(n)
    X = np.zeros(n)
    c = np.zeros(n)
    B = np.zeros((n, n))
    f = fn(b)
    if not math.isfinite(f):
        raise FloatingPointError("initial value in 'vmmin' is not finite")
    Fmin = f
    funcount = gradcount = 1
    g = gr(b)
    it = 1
    ilast = gradcount
    while True:
        if ilast == gradcount:
            for i in range(n):
                for j in range(i):
                    B[i, j] = 0.0
                B[i, i] = 1.0
        X[:] = b
        c[:] = g
        gradproj = 0.0
        for i in range(n):
            s = 0.0
            for j in range(i + 1):
                s -= B[i, j] * g[j]
            for j in range(i + 1, n):
                s -= B[j, i] * g[j]
            t[i] = s
            gradproj += s * g[i]

        if gradproj < 0.0:  # downhill: search along t
            steplength = 1.0
            accpoint = False
            while True:
                count = 0
                for i in range(n):
                    b[i] = X[i] + steplength * t[i]
                    if RELTEST + X[i] == RELTEST + b[i]:  # no change
                        count += 1
                if count < n:
                    f = fn(b)
                    funcount += 1
                    accpoint = math.isfinite(f) and (
                        f <= Fmin + gradproj * steplength * ACCTOL
                    )
                    if not accpoint:
                        steplength *= STEPREDN
                if count == n or accpoint:
                    break
            enough = (f > abstol) and abs(f - Fmin) > reltol * (abs(Fmin) + reltol)
            if not enough:  # value small or relative change low: stop
                count = n
                Fmin = f
            if count < n:  # making progress: BFGS update of B
                Fmin = f
                g = gr(b)
                gradcount += 1
                it += 1
                D1 = 0.0
                for i in range(n):
                    t[i] = steplength * t[i]
                    c[i] = g[i] - c[i]
                    D1 += t[i] * c[i]
                if D1 > 0:
                    D2 = 0.0
                    for i in range(n):
                        s = 0.0
                        for j in range(i + 1):
                            s += B[i, j] * c[j]
                        for j in range(i + 1, n):
                            s += B[j, i] * c[j]
                        X[i] = s
                        D2 += s * c[i]
                    D2 = 1.0 + D2 / D1
                    for i in range(n):
                        for j in range(i + 1):
                            B[i, j] += (
                                D2 * t[i] * t[j] - X[i] * t[j] - t[i] * X[j]
                            ) / D1
                else:
                    ilast = gradcount
            elif ilast < gradcount:  # no progress: reset B
                count = 0
                ilast = gradcount
        else:  # uphill: reset B unless it was just reset
            count = 0
            if ilast == gradcount:
                count = n
            else:
                ilast = gradcount
        if it >= maxit:
            break
        if gradcount - ilast > 2 * n:  # periodic restart
            ilast = gradcount
        if count == n and ilast == gradcount:
            break
    fail = 0 if it < maxit else 1
    return b, Fmin, fail, funcount, gradcount


def optim(
    par, fn: Callable, method: str, maxit: int | None = None, ndeps: float = 1e-3
) -> OptimResult:
    """``stats::optim(par, fn, method = method)`` with default control and no gradient.

    ``maxit`` defaults to optim's 500 for Nelder-Mead and 100 for BFGS. As in
    R's ``fminfn``, ``fn`` is never called at a non-finite parameter:
    ``FloatingPointError`` is raised instead.
    """
    par = np.array(par, dtype=float)

    def fminfn(p):
        if not np.all(np.isfinite(p)):
            raise FloatingPointError("non-finite value supplied by optim")
        return fn(p)

    if method == "Nelder-Mead":
        nm_maxit = 500 if maxit is None else maxit
        X, Fmin, fail, fncount = nmmin(fminfn, par, maxit=nm_maxit)
        return OptimResult(method, X, float(Fmin), fncount, None, fail)
    if method == "BFGS":
        b, Fmin, fail, fncount, grcount = vmmin(
            fminfn,
            lambda p: numgrad(fminfn, p, ndeps),
            par,
            maxit=100 if maxit is None else maxit,
        )
        return OptimResult(method, b, float(Fmin), fncount, grcount, fail)
    raise ValueError(f"unsupported method: {method!r}")
