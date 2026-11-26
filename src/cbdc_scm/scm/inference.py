# SPDX-License-Identifier: GPL-2.0-only
"""Inference for synthetic control: placebos in space, leave-one-out, an
in-time placebo and the donor-pool table (Abadie, Diamond & Hainmueller 2010,
2015).

An *estimator* is any callable ``estimator(treated, donors)`` whose result has
a ``gap`` Series (treated minus synthetic) indexed by year: :func:`oo_estimator`
wraps the outcome-only fit and :func:`synth_r_estimator` R ``Synth`` at a fixed
V. Placebo fits run one after another in this process. Pre-MSPE, the post/pre
RMSPE ratio and the interpolation flag are computed from ``gap`` by
:func:`rank_placebos`, so one code path serves both.

A fit whose pre-period RMSPE is at most ``1e-6`` interpolates its unit: it is
listed in ``PlaceboTable.excluded`` and left out of the ratios, never divided
by about 0. The p-value ``rank / n`` cannot fall below ``p_floor = 1 / n``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
import pandas as pd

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
    "placebo_ranking",
    "rank_placebos",
    "synth_r_estimator",
]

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
    - ``pre_mspe``: by unit, the excluded units included;
    - ``excluding_poor_fit``: the same table without the placebos whose
      pre-MSPE exceeds 5 times the treated unit's (``None`` on that table);
    - ``fits``: by unit, the estimator's result (from :func:`placebo_in_space`;
      ``None`` from :func:`rank_placebos`).
    """

    ratios: pd.Series
    rank: int
    n: int
    p: float
    p_floor: float
    excluded: list
    pre_mspe: pd.Series
    excluding_poor_fit: PlaceboTable | None = None
    fits: dict | None = None


@dataclass(frozen=True)
class InTimeResult:
    """An in-time placebo: the gap after the fake treatment year, up to the real one.

    It has no RMSPE ratio: with T0 <= 7 pre-years and 15 donors the pre-period
    fit can interpolate, which ``interpolation`` flags. ``w`` holds the fit's
    weights, indexed by donor.
    """

    gap: pd.Series
    max_abs_gap: float
    interpolation: bool
    w: pd.Series


def oo_estimator(
    Y_raw: pd.DataFrame,
    fit_years: range,
    post_years: range,
    demean: range | Literal["fit", "none"] = "fit",
) -> Callable:
    """``estimator(treated, donors)``: :func:`fit_outcome_only` on ``Y_raw``."""

    def estimator(treated, donors):
        return fit_outcome_only(Y_raw, treated, donors, fit_years, post_years, demean)

    return estimator


def synth_r_estimator(
    make_dp: Callable[..., DataPrep], custom_v_by_treated: dict | None = None
) -> Callable:
    """``estimator(treated, donors)``: ``synth()`` on ``make_dp(treated, donors)``
    at the V that ``custom_v_by_treated`` gives for ``treated``.

    Raises ``KeyError`` for a ``treated`` without a V: nested-V results come
    from R.
    """
    custom_v_by_treated = custom_v_by_treated or {}

    def estimator(treated, donors) -> SynthFit:
        if treated not in custom_v_by_treated:
            raise KeyError(f"no R V for {treated}")
        dp = make_dp(treated, donors)
        result = synth(dp, custom_v=custom_v_by_treated[treated])
        return SynthFit(pd.Series(result.gap, index=result.plot_years), result)

    return estimator


def _mspe(gap: pd.Series, years: range) -> float:
    return float((gap.loc[list(years)] ** 2).mean(skipna=False))


def _interpolates(pre_mspe):
    return np.sqrt(pre_mspe) <= INTERPOLATION_RMSPE


def _rank(ratios: pd.Series, ratio: float) -> int:
    """The rank of ``ratio`` among ``ratios``: 1 is the largest, and ties
    take the lower place (the count of ratios at least as large)."""
    return int((ratios >= ratio).sum())


def _table(pre_mspe: pd.Series, post_mspe: pd.Series, treated, excluding_poor_fit=None):
    interpolating = _interpolates(pre_mspe)
    fitted = pre_mspe[~interpolating]
    ratios = np.sqrt(post_mspe[fitted.index] / fitted)
    rank = _rank(ratios, ratios[treated])
    n = len(ratios)
    excluded = list(pre_mspe.index[interpolating])
    return PlaceboTable(
        ratios, rank, n, rank / n, 1 / n, excluded, pre_mspe, excluding_poor_fit
    )


def rank_placebos(gaps: dict, treated, pre_years, post_years) -> PlaceboTable:
    """Rank ``treated`` among the units of ``gaps`` (unit to gap Series) by the
    post/pre RMSPE ratio, leaving out the units that interpolate.

    Raises ``ValueError`` if a gap is missing a pre or post year, or if
    ``treated`` itself interpolates: it then has no ratio, so no ratio-based
    p-value.
    """
    pre_mspe = pd.Series({u: _mspe(gap, pre_years) for u, gap in gaps.items()})
    post_mspe = pd.Series({u: _mspe(gap, post_years) for u, gap in gaps.items()})
    missing = list(pre_mspe.index[pre_mspe.isna() | post_mspe.isna()])
    if missing:
        raise ValueError(
            f"gaps missing a pre or post year: {missing}; keep the units with data "
            "in every year (cbdc_scm.scm.inference.balanced_units)"
        )
    if _interpolates(pre_mspe[treated]):
        raise ValueError(
            f"the treated unit {treated!r} interpolates (pre-RMSPE <= 1e-6): "
            "it has no ratio-based p-value"
        )
    good_fit = pre_mspe <= POOR_FIT_FACTOR * pre_mspe[treated]
    poor_fit_out = _table(pre_mspe[good_fit], post_mspe[good_fit], treated)
    return _table(pre_mspe, post_mspe, treated, poor_fit_out)


def placebo_in_space(
    estimator, units: list, treated, pre_years: range, post_years: range
) -> PlaceboTable:
    """Fit every unit in ``units`` as if treated, on all the other units, and
    rank them with :func:`rank_placebos`; ``fits`` holds every fit.

    Each placebo's pool keeps the real treated unit.
    """
    units = list(units)
    fits = {u: estimator(u, [v for v in units if v != u]) for u in units}
    gaps = {u: fit.gap for u, fit in fits.items()}
    return replace(rank_placebos(gaps, treated, pre_years, post_years), fits=fits)


def placebo_ranking(placebo: PlaceboTable) -> pd.DataFrame:
    """By ranked unit: pre-MSPE, post/pre RMSPE ratio and the ratio's rank (1
    is the largest), with n, p = rank / n (the p if that unit were the treated
    one) and the floor 1 / n; indexed by unit, in rank order."""
    ratios = placebo.ratios
    rank = ratios.map(lambda ratio: _rank(ratios, ratio))
    table = pd.DataFrame(
        {
            "pre_mspe": placebo.pre_mspe[ratios.index],
            "ratio": ratios,
            "rank": rank,
            "n": placebo.n,
            "p": rank / placebo.n,
            "p_floor": placebo.p_floor,
        }
    )
    return table.rename_axis("unit").sort_values("rank")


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
    Y_raw: pd.DataFrame,
    treated,
    donors,
    fake_year: int,
    real_treatment_year=2021,
    fit_start: int = 2010,
) -> InTimeResult:
    """Outcome-only fit with a fake treatment in ``fake_year``.

    Fits and demeans over ``fit_start .. fake_year - 1``; the gap runs from
    ``fake_year`` to ``real_treatment_year - 1``.
    """
    fit_years = range(fit_start, fake_year)
    post_years = range(fake_year, real_treatment_year)
    fit = fit_outcome_only(Y_raw, treated, donors, fit_years, post_years)
    gap = fit.gap.loc[list(post_years)]
    return InTimeResult(
        gap=gap,
        max_abs_gap=float(gap.abs().max()),
        interpolation=bool(_interpolates(_mspe(fit.gap, fit_years))),
        w=fit.w,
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
        units = [treated, *donors]
        t = placebo_in_space(estimator, units, treated, fit_years, post_years)
        gap = t.fits[treated].gap
        rows[name] = {
            "donors": len(donors),
            "pre_mspe": float(t.pre_mspe[treated]),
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
