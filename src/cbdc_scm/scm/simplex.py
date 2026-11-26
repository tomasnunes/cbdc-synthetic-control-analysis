# SPDX-License-Identifier: GPL-2.0-only
"""Exact least squares over the unit simplex, with KKT and uniqueness certificates.

Solves the outcome-only synthetic-control problem (B = Z0, a = Z1)::

    min_w f(w) = ||a - B w||^2   s.t.  w >= 0,  1'w = 1.

Method
------
1. **NNLS start.** On the simplex ``||a - B w|| = ||C w||`` with ``C = B - a 1'``.
   One Lawson-Hanson NNLS solve, ``u* = argmin_{u >= 0} ||[C; 1'] u - [0; 1]||^2``,
   gives the minimiser as ``w = u* / 1'u*``: writing ``u = s w`` with ``s = 1'u``,
   the objective is ``s^2 ||C w||^2 + (s - 1)^2``, whose minimum over ``s``,
   ``||C w||^2 / (1 + ||C w||^2)``, increases with ``||C w||``.
2. **Primal active set** (Nocedal & Wright 2006, Algorithm 16.3) from that point,
   which removes the NNLS rounding. Faces with more free weights than ``k + 1``
   use minimum-norm solves (the face problem is always consistent for least
   squares). A weight released and blocked again by a zero step has a negative
   multiplier that is rounding noise: it is fixed again and passed over until
   the point moves, and the other zero weights are still checked.

KKT certificate
---------------
With ``g = grad f(w) = 2 B'(B w - a)``, the equality multiplier ``nu = -w'g`` and
the bound multipliers ``mu = g + nu 1`` (exact at an optimum, where ``w'mu = 0``):

- ``stationarity``: ``max_j max(-mu_j, 0)``, the Lagrangian gradient
  ``g + nu 1 - max(mu, 0)`` left by sign-feasible multipliers;
- ``complementarity``: ``max_j w_j |mu_j|``;
- ``feasibility``: ``max(max_j -w_j, |1'w - 1|, 0)``;
- ``min_inactive_multiplier``: the smallest ``mu_j`` over the zero weights
  (``inf`` when no weight is zero).

The residuals are absolute: they scale with the outcome squared, so a fit on
level data (the Germany case, GDP per capita) shows a stationarity of about
6e-7 at the exact optimum, where the thesis fits show about 1e-15.

Uniqueness
----------
The fit ``B w*`` is the same at every optimum, so the optimal set is
``{w in simplex : B w = B w*}``. It is the single point ``w*`` when, with ``S``
the support, ``[B_S; 1']`` has full column rank and every zero weight has a
multiplier above ``1e-10 * max(1, max|B'B|, max|B'a|)`` (strict
complementarity; the scale keeps rounding noise in a zero multiplier, about
``eps * max|B'B|``, from passing for a strict one). For feasible ``w``,
``f(w) >= f(w*) + g'(w - w*) = f(w*) + mu'w``; at another optimum ``mu'w = 0``,
so ``w`` is zero off ``S``, and ``[B_S; 1'](w_S - w*_S) = 0`` forces ``w = w*``.

Otherwise :func:`uniqueness_ranges` bounds each weight over the relaxed set
``{w in simplex : |B w - B w*|_inf <= fit_tol}`` with 2J linear programs, and a
range of width ``<= 1e-7`` (100 x ``fit_tol``) counts as collapsed: the
relaxed set itself is about 20 x ``fit_tol`` wide on the thesis data.
:func:`gap_interval` bounds the post-period synthetic ``Ypost @ w`` over the
same set (Abadie & L'Hour 2021).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog, nnls

__all__ = ["SimplexFit", "gap_interval", "simplex_lsq", "uniqueness_ranges"]

STRICT_MULTIPLIER = 1e-10
"""A zero weight's multiplier must exceed this, times the problem's scale
``max(1, max|B'B|, max|B'a|)``, for the algebraic certificate."""

COLLAPSED_WIDTH = 1e-7
"""An LP range at most this wide counts as a single point."""

# HiGHS's default tolerances (1e-7) are looser than fit_tol (1e-9).
_HIGHS_OPTIONS = {
    "primal_feasibility_tolerance": 1e-10,
    "dual_feasibility_tolerance": 1e-10,
}

# A face step this small (in weight units) means the current point is the face minimum.
_ZERO_STEP = 1e-13

# A blocking step this short right after a release means the release was rounding noise.
_ZERO_BLOCKING_STEP = 1e-15


@dataclass(frozen=True)
class SimplexFit:
    """Result of :func:`simplex_lsq`.

    - ``w``: the J weights, exactly zero off the support;
    - ``objective``: ``||a - B w||^2``;
    - ``kkt``: the residuals named in the module docstring;
    - ``certified_unique``: ``w`` is the only minimiser, by the algebraic
      certificate or because every LP range collapsed;
    - ``w_range``: J x 2 ``[min, max]`` of each weight over the optimal set,
      or ``None`` when the algebraic certificate held and no LP was solved;
    - ``support``: indices of the positive weights.
    """

    w: np.ndarray
    objective: float
    kkt: dict[str, float]
    certified_unique: bool
    w_range: np.ndarray | None
    support: np.ndarray


def simplex_lsq(B, a, tol: float = 1e-11) -> SimplexFit:
    """Minimise ``||a - B w||^2`` over the unit simplex; ``B`` is k x J.

    ``tol`` is the active set's release threshold, relative to the problem's
    scale: a zero weight is freed while its multiplier is below
    ``-tol * max(1, max|B'B|, max|B'a|)``.
    """
    B = np.asarray(B, dtype=float)
    a = np.asarray(a, dtype=float).reshape(-1)
    G, g = B.T @ B, -(B.T @ a)
    scale = max(1.0, float(np.abs(G).max()), float(np.abs(g).max()))
    w = _active_set(G, g, _nnls_start(B, a), tol * scale)
    w = np.maximum(w, 0.0)
    w /= w.sum()

    kkt = _kkt(B, a, w)
    support = np.flatnonzero(w > 0)
    face = np.vstack([B[:, support], np.ones(support.size)])
    certified = bool(
        np.linalg.matrix_rank(face) == support.size
        and kkt["min_inactive_multiplier"] > STRICT_MULTIPLIER * scale
    )
    w_range = None
    if not certified:
        w_range = uniqueness_ranges(B, w)
        certified = bool(np.all(w_range[:, 1] - w_range[:, 0] <= COLLAPSED_WIDTH))

    residual = a - B @ w
    return SimplexFit(
        w=w,
        objective=float(residual @ residual),
        kkt=kkt,
        certified_unique=certified,
        w_range=w_range,
        support=support,
    )


def uniqueness_ranges(B, w_star, fit_tol: float = 1e-9) -> np.ndarray:
    """``[min, max]`` of each weight over the optimal set (J x 2), by 2J LPs.

    The optimal set is relaxed to ``{w in simplex : |B w - B w*|_inf <= fit_tol}``;
    given the optimum ``w_star`` it depends on ``B`` alone.
    """
    B = np.asarray(B, dtype=float)
    return _extremes(np.eye(B.shape[1]), B, w_star, fit_tol)


def gap_interval(B, w_star, Ypost, fit_tol: float = 1e-9) -> np.ndarray:
    """Per-year ``[min, max]`` of ``Ypost @ w`` over the optimal set (T_post x 2).

    ``Ypost`` is T_post x J (the donors' post-period outcomes); the optimal set
    is as in :func:`uniqueness_ranges`.
    """
    return _extremes(np.atleast_2d(np.asarray(Ypost, dtype=float)), B, w_star, fit_tol)


def _extremes(C, B, w_star, fit_tol):
    """``[min, max]`` of each row of ``C @ w`` over the relaxed optimal set."""
    B = np.asarray(B, dtype=float)
    fit = B @ np.asarray(w_star, dtype=float)
    J = B.shape[1]
    constraints = {
        "A_ub": np.vstack([B, -B]),
        "b_ub": np.concatenate([fit + fit_tol, fit_tol - fit]),
        "A_eq": np.ones((1, J)),
        "b_eq": [1.0],
        "bounds": (0.0, None),
    }
    out = np.empty((C.shape[0], 2))
    for i, c in enumerate(C):
        for col, sign in ((0, 1.0), (1, -1.0)):
            lp = linprog(
                sign * c, method="highs", options=_HIGHS_OPTIONS, **constraints
            )
            if lp.status != 0:
                raise RuntimeError(f"optimal-set LP failed: {lp.message}")
            out[i, col] = sign * lp.fun
    return out


def _nnls_start(B, a):
    """The NNLS minimiser (module docstring), or the best vertex if NNLS fails."""
    k, J = B.shape
    C = B - a[:, None]
    target = np.zeros(k + 1)
    target[k] = 1.0
    try:
        u, _ = nnls(np.vstack([C, np.ones((1, J))]), target, maxiter=20 * J)
    except RuntimeError:  # iteration limit
        u = np.zeros(J)
    if np.all(np.isfinite(u)) and u.sum() > 0:
        return u / u.sum()
    w = np.zeros(J)
    w[int(np.argmin(np.sum(C**2, axis=0)))] = 1.0
    return w


def _active_set(G, g, w, release):
    """Primal active set for ``min 1/2 w'G w + g'w`` over the simplex, from ``w``.

    A zero weight is freed while its multiplier is below ``-release``; one whose
    release proved to be rounding noise is passed over until ``w`` moves.
    """
    J = w.size
    free = w > 0
    noise = np.zeros(J, dtype=bool)
    w = w.copy()
    released = -1
    for _ in range(4 * J + 10):
        F = np.flatnonzero(free)
        r = G @ w + g
        p = _face_step(G[np.ix_(F, F)], r[F])
        if np.max(np.abs(p)) > _ZERO_STEP:
            alpha, block = 1.0, -1
            neg = p < 0
            if np.any(neg):
                ratios = -w[F][neg] / p[neg]
                j = int(np.argmin(ratios))
                if ratios[j] < 1.0:
                    alpha = max(float(ratios[j]), 0.0)
                    block = int(F[np.flatnonzero(neg)[j]])
            if block >= 0 and block == released and alpha <= _ZERO_BLOCKING_STEP:
                # Undo the release (w has not moved) and check the other weights.
                free[block] = False
                noise[block] = True
                F = np.flatnonzero(free)
            else:
                w[F] += alpha * p
                np.maximum(w, 0.0, out=w)
                if alpha > _ZERO_BLOCKING_STEP:
                    noise[:] = False
                released = -1
                if block >= 0:
                    w[block] = 0.0
                    free[block] = False
                    continue
                r = G @ w + g  # full step: w is now the face minimum
        mu = r - np.mean(r[F])  # bound multipliers (half-gradient scale)
        mu[free | noise] = np.inf
        i = int(np.argmin(mu))
        if mu[i] >= -release:
            return w
        free[i] = True
        released = i
    raise RuntimeError(
        f"simplex_lsq: active set did not converge in {4 * J + 10} iterations"
    )


def _face_step(G_FF, r_F):
    """Step ``p`` to the minimum on the current face, keeping ``1'p = 0``."""
    n = r_F.size
    K = np.zeros((n + 1, n + 1))
    K[:n, :n] = G_FF
    K[:n, n] = 1.0
    K[n, :n] = 1.0
    rhs = np.concatenate([-r_F, [0.0]])
    try:
        sol = np.linalg.solve(K, rhs)
        if np.all(np.isfinite(sol)) and np.linalg.norm(K @ sol - rhs) <= 1e-10 * (
            1.0 + np.linalg.norm(rhs)
        ):
            return sol[:n]
    except np.linalg.LinAlgError:
        pass
    return np.linalg.lstsq(K, rhs, rcond=None)[0][:n]


def _kkt(B, a, w):
    """KKT residuals of ``w`` (module docstring)."""
    grad = 2.0 * (B.T @ (B @ w - a))
    mu = grad - float(w @ grad)
    inactive = mu[w == 0]
    min_inactive = float(inactive.min()) if inactive.size else float("inf")
    return {
        "stationarity": float(max(0.0, -mu.min())),
        "complementarity": float(np.max(w * np.abs(mu))),
        "feasibility": float(max(0.0, -w.min(), abs(w.sum() - 1.0))),
        "min_inactive_multiplier": min_inactive,
    }
