# SPDX-License-Identifier: GPL-2.0-only
# Ported from kernlab 0.9-32: R/ipop.R (the smw == 0 branch), with the checks of
# R 4.3.3's solve() (src/modules/lapack/Lapack.c, La_solve).
"""``kernlab::ipop``, the interior-point QP solver R ``Synth`` uses for W.

``ipop`` solves ``min_x c'x + 1/2 x'Hx`` subject to ``b <= A x <= b + r`` and
``l <= x <= u`` by LOQO's primal-dual predictor-corrector method (Vanderbei),
exactly as kernlab writes it: the same starting point, steps, step-length rule
(``margin``), stopping rule on significant figures of the objective (``sigf``)
and initial slack bound (``bound``). It stops early by design, so its answer
is not the exact QP minimum (on the thesis's LOO-13 case, W is 2.6e-4 away).

Only the ``smw == 0`` branch (square H) is ported. It is the only one Synth
reaches, because Synth always passes the J x J matrix ``H = X0' V X0``. Names
follow the R source, so the two read side by side.

Each linear system is solved as R's ``solve()`` solves it: LAPACK ``dgesv``,
then ``dgecon``. A reciprocal condition number below machine epsilon raises
``LinAlgError`` ("computationally singular") where R stops with that error
(inside ``optimx``, the method that hit it fails).

:func:`ipop_synth` is :func:`ipop` for the problem Synth always passes
(``A = t(rep(1, J))``, ``b = 1``, ``l = 0``, ``u = 1``, ``r = 0``), with the
length-1 dual quantities held as floats, so it has less overhead. Its
``A %*% x`` is the left-to-right sum R's BLAS computes for a row of ones.

Results match R to about 1e-14 in W on the thesis and Basque fixtures, not bit
for bit: LAPACK and BLAS round differently from R's reference builds, and the
last ipop iterations amplify those differences.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.linalg.lapack import dgecon, dgesv

from .rnum import r_sum

_EPS = np.finfo(float).eps  # solve()'s default tol, .Machine$double.eps


@dataclass
class IpopResult:
    primal: np.ndarray
    dual: np.ndarray
    how: str
    iterations: int
    sigfig: float


def _solve(AP: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """``solve(AP, rhs)``: LAPACK ``dgesv``, then R's singularity checks."""
    lu, _, x, info = dgesv(AP, rhs)
    if info > 0:
        raise np.linalg.LinAlgError(
            f"Lapack routine dgesv: system is exactly singular: U[{info},{info}] = 0"
        )
    rcond, _ = dgecon(lu, np.linalg.norm(AP, 1), norm="1")
    if rcond < _EPS:
        raise np.linalg.LinAlgError(
            f"system is computationally singular: reciprocal condition number = {rcond:g}"
        )
    return x


def _sigfig(primal_obj: float, dual_obj: float) -> float:
    """``max(-log10(abs(primal.obj - dual.obj) / (abs(primal.obj) + 1)), 0)``."""
    diff = abs(primal_obj - dual_obj)
    if diff == 0.0:
        return math.inf  # R: -log10(0) is Inf
    return max(-math.log10(diff / (abs(primal_obj) + 1.0)), 0.0)


def ipop(
    c, H, A, b, l, u, r, sigf=7, maxiter=40, margin=0.05, bound=10.0
) -> IpopResult:
    """``kernlab::ipop(c, H, A, b, l, u, r, sigf, maxiter, margin, bound)``."""
    H = np.asarray(H, dtype=float)
    if H.ndim != 2 or H.shape[0] != H.shape[1]:
        raise ValueError("only kernlab's smw == 0 branch (square H) is ported")
    n = H.shape[0]
    A = np.atleast_2d(np.asarray(A, dtype=float))
    m = A.shape[0]
    c, b, l, u, r = (np.atleast_1d(np.asarray(a, dtype=float)) for a in (c, b, l, u, r))
    if n != c.size:
        raise ValueError("H and c are incompatible!")
    if n != A.shape[1]:
        raise ValueError("A and c are incompatible!")
    if m != b.size:
        raise ValueError("A and b are incompatible!")
    if n != u.size or n != l.size:
        raise ValueError("u and l must have one entry per column of H")

    H_diag = np.diag(H).copy()
    # max(svd(c)$d) + 1: the one singular value of a vector is its norm. R also
    # tracks the primal infeasibility, but it never reaches the result (below).
    c_plus_1 = np.linalg.norm(c) + 1.0

    # AP = [[-H.x, t(A)], [A, H.y]], with H.x = H, diag(H.x) = H.diag + 1, H.y = I.
    diag_x, diag_y = np.arange(n), n + np.arange(m)
    AP = np.zeros((n + m, n + m))
    AP[:n, :n] = -H
    AP[diag_x, diag_x] = -(H_diag + 1.0)
    AP[n:, :n] = A
    AP[:n, n:] = A.T
    AP[diag_y, diag_y] = 1.0
    s_tmp = _solve(AP, np.concatenate([c, b]))
    x = s_tmp[:n]
    y = s_tmp[n:]

    g = np.maximum(np.abs(x - l), bound)
    z = np.maximum(np.abs(x), bound)
    t = np.maximum(np.abs(u - x), bound)
    s = np.maximum(np.abs(x), bound)
    v = np.maximum(np.abs(y), bound)
    w = np.maximum(np.abs(y), bound)
    p = np.maximum(np.abs(r - w), bound)
    q = np.maximum(np.abs(y), bound)
    mu = (z @ g + v @ w + s @ t + p @ q) / (2 * (m + n))

    sigfig = 0.0
    counter = 0
    dual_infeasibility = 0.0
    while counter < maxiter:
        counter += 1
        H_dot_x = H @ x
        rho = b - A @ x + w
        nu = l - x + g
        tau = u - x - t
        alpha = r - w - p
        sigma = c - A.T @ y - z + s + H_dot_x
        beta = y + q - v
        gamma_z = -z
        gamma_w = -w
        gamma_s = -s
        gamma_q = -q
        x_dot_H_dot_x = x @ H_dot_x
        dual_infeasibility = np.linalg.norm(np.concatenate([sigma, beta])) / c_plus_1
        primal_obj = c @ x + 0.5 * x_dot_H_dot_x
        dual_obj = b @ y - 0.5 * x_dot_H_dot_x + l @ z - u @ s - r @ q
        sigfig = _sigfig(primal_obj, dual_obj)
        if sigfig >= sigf:
            break

        # Predictor step.
        hat_beta = beta - v * gamma_w / w
        hat_alpha = alpha - p * gamma_q / q
        hat_nu = nu + g * gamma_z / z
        hat_tau = tau - t * gamma_s / s
        d = z / g + s / t
        e = 1.0 / (v / w + q / p)
        AP[diag_x, diag_x] = -(H_diag + d)
        AP[diag_y, diag_y] = e
        c_x = sigma - z * hat_nu / g - s * hat_tau / t
        c_y = rho - e * (hat_beta - q * hat_alpha / p)
        s1_tmp = _solve(AP, np.concatenate([c_x, c_y]))
        delta_x = s1_tmp[:n]
        delta_y = s1_tmp[n:]
        delta_w = -e * (hat_beta - q * hat_alpha / p + delta_y)
        delta_s = s * (delta_x - hat_tau) / t
        delta_z = z * (hat_nu - delta_x) / g
        delta_q = q * (delta_w - hat_alpha) / p
        delta_v = v * (gamma_w - delta_w) / w
        delta_p = p * (gamma_q - delta_q) / q
        delta_g = g * (gamma_z - delta_z) / z
        delta_t = t * (gamma_s - delta_s) / s
        alfa = -(1 - margin) / min(
            np.min(delta_g / g),
            np.min(delta_w / w),
            np.min(delta_t / t),
            np.min(delta_p / p),
            np.min(delta_z / z),
            np.min(delta_v / v),
            np.min(delta_s / s),
            np.min(delta_q / q),
            -1.0,
        )
        ratio = (alfa - 1) / (alfa + 10)
        newmu = mu * (ratio * ratio)

        # Corrector step.
        gamma_z = mu / g - z - delta_z * delta_g / g
        gamma_w = mu / v - w - delta_w * delta_v / v
        gamma_s = mu / t - s - delta_s * delta_t / t
        gamma_q = mu / p - q - delta_q * delta_p / p
        hat_beta = beta - v * gamma_w / w
        hat_alpha = alpha - p * gamma_q / q
        hat_nu = nu + g * gamma_z / z
        hat_tau = tau - t * gamma_s / s
        c_x = sigma - z * hat_nu / g - s * hat_tau / t
        c_y = rho - e * (hat_beta - q * hat_alpha / p)
        s1_tmp = _solve(AP, np.concatenate([c_x, c_y]))
        delta_x = s1_tmp[:n]
        delta_y = s1_tmp[n:]
        delta_w = -e * (hat_beta - q * hat_alpha / p + delta_y)
        delta_s = s * (delta_x - hat_tau) / t
        delta_z = z * (hat_nu - delta_x) / g
        delta_q = q * (delta_w - hat_alpha) / p
        delta_v = v * (gamma_w - delta_w) / w
        delta_p = p * (gamma_q - delta_q) / q
        delta_g = g * (gamma_z - delta_z) / z
        delta_t = t * (gamma_s - delta_s) / s
        alfa = -(1 - margin) / min(
            np.min(delta_g / g),
            np.min(delta_w / w),
            np.min(delta_t / t),
            np.min(delta_p / p),
            np.min(delta_z / z),
            np.min(delta_v / v),
            np.min(delta_s / s),
            np.min(delta_q / q),
            -1.0,
        )
        x = x + delta_x * alfa
        g = g + delta_g * alfa
        w = w + delta_w * alfa
        t = t + delta_t * alfa
        p = p + delta_p * alfa
        y = y + delta_y * alfa
        z = z + delta_z * alfa
        v = v + delta_v * alfa
        s = s + delta_s * alfa
        q = q + delta_q * alfa
        mu = newmu

    # R assigns "primal and dual infeasible" and "primal infeasible" first, but
    # its closing if/else always overwrites them, so only the dual counts.
    if sigfig > sigf and counter < maxiter:
        how = "converged"
    elif dual_infeasibility > 1e6:
        how = "dual infeasible"
    else:
        how = "slow convergence, change bound?"
    return IpopResult(primal=x, dual=y, how=how, iterations=counter, sigfig=sigfig)


def ipop_synth(c, H, sigf=5, maxiter=1000, margin=5e-4, bound=10.0) -> np.ndarray:
    """:func:`ipop` with Synth's A, b, l, u and r; returns the primal x (W)."""
    H = np.asarray(H, dtype=float)
    c = np.asarray(c, dtype=float).reshape(-1)
    n = H.shape[0]
    l = np.zeros(n)
    u = np.ones(n)
    b = 1.0
    r = 0.0

    H_diag = np.diag(H).copy()
    diag = np.arange(n)
    AP = np.zeros((n + 1, n + 1))
    AP[:n, :n] = -H
    AP[diag, diag] = -(H_diag + 1.0)
    AP[n, :n] = 1.0
    AP[:n, n] = 1.0
    AP[n, n] = 1.0
    rhs = np.empty(n + 1)
    rhs[:n] = c
    rhs[n] = b
    s_tmp = _solve(AP, rhs)
    x = s_tmp[:n]
    y = float(s_tmp[n])

    g = np.maximum(np.abs(x - l), bound)
    z = np.maximum(np.abs(x), bound)
    t = np.maximum(np.abs(u - x), bound)
    s = np.maximum(np.abs(x), bound)
    v = max(abs(y), bound)
    w = max(abs(y), bound)
    p = max(abs(r - w), bound)
    q = max(abs(y), bound)
    mu = (z @ g + v * w + s @ t + p * q) / (2 * (1 + n))

    counter = 0
    while counter < maxiter:
        counter += 1
        H_dot_x = H @ x
        rho = b - r_sum(x) + w  # A %*% x: R's dgemv adds 1 * x[j] left to right
        nu = l - x + g
        tau = u - x - t
        alpha = r - w - p
        sigma = c - y - z + s + H_dot_x
        beta = y + q - v
        gamma_z = -z
        gamma_w = -w
        gamma_s = -s
        gamma_q = -q
        x_dot_H_dot_x = x @ H_dot_x
        primal_obj = c @ x + 0.5 * x_dot_H_dot_x
        dual_obj = b * y - 0.5 * x_dot_H_dot_x + l @ z - u @ s - r * q
        if _sigfig(primal_obj, dual_obj) >= sigf:
            break

        # Predictor step.
        hat_beta = beta - v * gamma_w / w
        hat_alpha = alpha - p * gamma_q / q
        hat_nu = nu + g * gamma_z / z
        hat_tau = tau - t * gamma_s / s
        d = z / g + s / t
        e = 1.0 / (v / w + q / p)
        AP[diag, diag] = -(H_diag + d)
        AP[n, n] = e
        rhs[:n] = sigma - z * hat_nu / g - s * hat_tau / t
        rhs[n] = rho - e * (hat_beta - q * hat_alpha / p)
        s1_tmp = _solve(AP, rhs)
        delta_x = s1_tmp[:n]
        delta_y = s1_tmp[n]
        delta_w = -e * (hat_beta - q * hat_alpha / p + delta_y)
        delta_s = s * (delta_x - hat_tau) / t
        delta_z = z * (hat_nu - delta_x) / g
        delta_q = q * (delta_w - hat_alpha) / p
        delta_v = v * (gamma_w - delta_w) / w
        delta_p = p * (gamma_q - delta_q) / q
        delta_g = g * (gamma_z - delta_z) / z
        delta_t = t * (gamma_s - delta_s) / s
        alfa = -(1 - margin) / min(
            np.min(delta_g / g),
            delta_w / w,
            np.min(delta_t / t),
            delta_p / p,
            np.min(delta_z / z),
            delta_v / v,
            np.min(delta_s / s),
            delta_q / q,
            -1.0,
        )
        ratio = (alfa - 1) / (alfa + 10)
        newmu = mu * (ratio * ratio)

        # Corrector step.
        gamma_z = mu / g - z - delta_z * delta_g / g
        gamma_w = mu / v - w - delta_w * delta_v / v
        gamma_s = mu / t - s - delta_s * delta_t / t
        gamma_q = mu / p - q - delta_q * delta_p / p
        hat_beta = beta - v * gamma_w / w
        hat_alpha = alpha - p * gamma_q / q
        hat_nu = nu + g * gamma_z / z
        hat_tau = tau - t * gamma_s / s
        rhs[:n] = sigma - z * hat_nu / g - s * hat_tau / t
        rhs[n] = rho - e * (hat_beta - q * hat_alpha / p)
        s1_tmp = _solve(AP, rhs)
        delta_x = s1_tmp[:n]
        delta_y = s1_tmp[n]
        delta_w = -e * (hat_beta - q * hat_alpha / p + delta_y)
        delta_s = s * (delta_x - hat_tau) / t
        delta_z = z * (hat_nu - delta_x) / g
        delta_q = q * (delta_w - hat_alpha) / p
        delta_v = v * (gamma_w - delta_w) / w
        delta_p = p * (gamma_q - delta_q) / q
        delta_g = g * (gamma_z - delta_z) / z
        delta_t = t * (gamma_s - delta_s) / s
        alfa = -(1 - margin) / min(
            np.min(delta_g / g),
            delta_w / w,
            np.min(delta_t / t),
            delta_p / p,
            np.min(delta_z / z),
            delta_v / v,
            np.min(delta_s / s),
            delta_q / q,
            -1.0,
        )
        x = x + delta_x * alfa
        g = g + delta_g * alfa
        w = w + delta_w * alfa
        t = t + delta_t * alfa
        p = p + delta_p * alfa
        y = y + delta_y * alfa
        z = z + delta_z * alfa
        v = v + delta_v * alfa
        s = s + delta_s * alfa
        q = q + delta_q * alfa
        mu = newmu
    return x
