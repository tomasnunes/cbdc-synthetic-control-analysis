# SPDX-License-Identifier: GPL-2.0-only
"""Inference for synthetic control: placebos in space, leave-one-out, an
in-time placebo and the donor-pool table (Abadie, Diamond & Hainmueller 2010,
2015).

An *estimator* is any callable ``estimator(treated, donors)`` whose result has
a ``gap`` Series (treated minus synthetic) indexed by year: :func:`oo_estimator`
wraps the outcome-only fit and :func:`synth_r_estimator` R ``Synth`` at a fixed
V. Pre-MSPE, the post/pre RMSPE ratio and the interpolation flag are computed
here from ``gap``, so one code path serves both.

A fit whose pre-period RMSPE is at most ``1e-6`` interpolates its unit: it is
listed in ``PlaceboTable.excluded`` and left out of the ratios, never divided
by about 0. The p-value ``rank / n`` cannot fall below ``p_floor = 1 / n``.
"""

from __future__ import annotations

import multiprocessing
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from typing import Literal

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from cbdc_scm.scm.outcome_only import INTERPOLATION_RMSPE, fit_outcome_only
from cbdc_scm.scm.synth_r.dataprep import DataPrep
from cbdc_scm.scm.synth_r.synth import SynthResult, synth

__all__ = [
    "InTimeResult",
    "PlaceboTable",
    "SynthFit",
    "balanced_units",
    "donor_pool_table",
    "in_time_placebo",
    "leave_one_out",
    "oo_estimator",
    "placebo_in_space",
    "synth_r_estimator",
]

FIT_START = 2010
"""First year of the thesis fit window; the in-time placebo fits from here."""

POOR_FIT_FACTOR = 5.0
"""Placebos with pre-MSPE above this multiple of the treated unit's fit poorly."""


@dataclass(frozen=True)
class SynthFit:
    """A fixed-V ``synth()`` run, with its gap as a year-indexed Series."""

    gap: pd.Series
    result: SynthResult


@dataclass(frozen=True)
class PlaceboTable:
    """Placebo-in-space ranking by the post/pre RMSPE ratio.

    - ``ratios``: by unit, the treated unit included and interpolating units
      left out;
    - ``rank``: the number of units whose ratio is at least the treated unit's
      (1 is the largest);
    - ``n``: the number of units ranked; ``p = rank / n``, ``p_floor = 1 / n``;
    - ``excluded``: the interpolating units (pre-RMSPE ``<= 1e-6``);
    - ``excluding_poor_fit``: the same table without the placebos whose
      pre-MSPE exceeds 5 times the treated unit's (``None`` on that table).
    """

    ratios: pd.Series
    rank: int
    n: int
    p: float
    p_floor: float
    excluded: list
    excluding_poor_fit: PlaceboTable | None = None


@dataclass(frozen=True)
class InTimeResult:
    """An in-time placebo: the gap after the fake treatment year, up to the real one.

    It has no RMSPE ratio: with T0 <= 7 pre-years and 15 donors the pre-period
    fit can interpolate, which ``interpolation`` flags.
    """

    gap: pd.Series
    max_abs_gap: float
    interpolation: bool


def _fit_outcome_only(Y_raw, fit_years, post_years, demean, treated, donors):
    return fit_outcome_only(Y_raw, treated, donors, fit_years, post_years, demean)


def oo_estimator(
    Y_raw: pd.DataFrame,
    fit_years: range,
    post_years: range,
    demean: range | Literal["fit", "none"] = "fit",
) -> Callable:
    """``estimator(treated, donors)``: :func:`fit_outcome_only` on ``Y_raw``."""
    return partial(_fit_outcome_only, Y_raw, fit_years, post_years, demean)


def _fit_synth(make_dp, custom_v_by_treated, treated, donors) -> SynthFit:
    custom_v = (custom_v_by_treated or {}).get(treated)
    result = synth(make_dp(treated, donors), custom_v=custom_v)
    return SynthFit(gap=pd.Series(result.gap, index=result.plot_years), result=result)


def synth_r_estimator(
    make_dp: Callable[..., DataPrep], custom_v_by_treated: dict | None = None
) -> Callable:
    """``estimator(treated, donors)``: ``synth()`` on ``make_dp(treated, donors)``
    at the V that ``custom_v_by_treated`` gives for ``treated``.

    Without a V for ``treated``, ``synth()`` raises: nested-V results come
    from R. Both arguments must pickle, since placebos run in worker
    processes.
    """
    return partial(_fit_synth, make_dp, custom_v_by_treated)


def _mspe(gap: pd.Series, years: range) -> float:
    return float((gap.loc[list(years)] ** 2).mean())


def _interpolates(pre_mspe):
    return np.sqrt(pre_mspe) <= INTERPOLATION_RMSPE


def _limit_threads() -> None:
    threadpool_limits(1)  # stays in force for the worker's lifetime


def _run_in_pool(estimator, jobs: list[tuple]) -> list:
    """``estimator(treated, donors)`` for each job, in worker processes
    limited to one BLAS/OpenMP thread each.

    Workers are spawned on every platform (forking a parent whose BLAS
    threads are running can deadlock), so ``estimator`` must pickle.
    """
    spawn = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(mp_context=spawn, initializer=_limit_threads) as pool:
        return list(pool.map(estimator, *zip(*jobs)))


def _table(ratios: pd.Series, treated, excluded: list, excluding_poor_fit=None):
    rank = int((ratios >= ratios[treated]).sum())
    n = len(ratios)
    return PlaceboTable(ratios, rank, n, rank / n, 1 / n, excluded, excluding_poor_fit)


def placebo_in_space(
    estimator, units: list, treated, pre_years: range, post_years: range
) -> PlaceboTable:
    """Fit every unit in ``units`` as if treated, on all the other units.

    Each placebo's pool keeps the real treated unit. The fits run in a process
    pool.
    """
    units = list(units)
    pools = [(u, [v for v in units if v != u]) for u in units]
    results = _run_in_pool(estimator, pools)
    pre_mspe = pd.Series([_mspe(r.gap, pre_years) for r in results], index=units)
    post_mspe = pd.Series([_mspe(r.gap, post_years) for r in results], index=units)

    interpolating = _interpolates(pre_mspe)
    excluded = list(pre_mspe.index[interpolating])
    fitted = pre_mspe[~interpolating]
    ratios = np.sqrt(post_mspe[fitted.index] / fitted)
    good_fit = ratios[fitted <= POOR_FIT_FACTOR * fitted[treated]]
    return _table(ratios, treated, excluded, _table(good_fit, treated, excluded))


def leave_one_out(estimator, treated, donors, weights, threshold=1e-3) -> dict:
    """Refit without each donor whose weight exceeds ``threshold``, keyed by
    the donor dropped."""
    donors = list(donors)
    return {
        d: estimator(treated, [x for x in donors if x != d])
        for d in donors
        if weights[d] > threshold
    }


def in_time_placebo(
    Y_raw: pd.DataFrame, treated, donors, fake_year: int, real_treatment_year=2021
) -> InTimeResult:
    """Outcome-only fit with a fake treatment in ``fake_year``.

    Fits and demeans over ``FIT_START .. fake_year - 1``; the gap runs from
    ``fake_year`` to ``real_treatment_year - 1``.
    """
    fit_years = range(FIT_START, fake_year)
    post_years = range(fake_year, real_treatment_year)
    fit = fit_outcome_only(Y_raw, treated, donors, fit_years, post_years)
    gap = fit.gap.loc[list(post_years)]
    return InTimeResult(
        gap=gap,
        max_abs_gap=float(gap.abs().max()),
        interpolation=bool(_interpolates(_mspe(fit.gap, fit_years))),
    )


def donor_pool_table(
    Y_raw: pd.DataFrame,
    treated,
    pools: dict[str, list],
    fit_years: range,
    post_years: range,
) -> pd.DataFrame:
    """Outcome-only fit and placebo ranking of ``treated`` per donor pool.

    One row per pool: the number of donors, the pre-MSPE, the gap in the last
    post year, and the placebo rank, n and p over the pool plus ``treated``.
    """
    estimator = oo_estimator(Y_raw, fit_years, post_years)
    rows = {}
    for name, donors in pools.items():
        gap = estimator(treated, donors).gap
        units = [treated, *donors]
        t = placebo_in_space(estimator, units, treated, fit_years, post_years)
        rows[name] = {
            "donors": len(donors),
            "pre_mspe": _mspe(gap, fit_years),
            "gap_end": float(gap.loc[post_years[-1]]),
            "rank": t.rank,
            "n": t.n,
            "p": t.p,
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def balanced_units(Y: pd.DataFrame, start: int, end: int) -> list:
    """Units (columns of the years x units matrix ``Y``) with an outcome in
    every year from ``start`` to ``end``; a year missing from ``Y`` counts as
    missing data."""
    complete = Y.reindex(range(start, end + 1)).notna().all()
    return list(complete.index[complete])
