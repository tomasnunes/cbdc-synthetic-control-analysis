# SPDX-License-Identifier: GPL-2.0-only
"""Outcome-only demeaned synthetic control (the corrected thesis estimator).

With ``Y`` each unit's outcome minus its mean over the demeaning window
(by default the fit window), the weights are::

    w* = argmin over the simplex of  sum_{t in fit years} (Y1t - sum_j wj Yjt)^2,

solved exactly by :func:`~cbdc_scm.scm.simplex.simplex_lsq`. Demeaned over
the fit window, and with weights summing to one, this is synthetic control
with an unrestricted intercept (Doudchenko & Imbens 2016). Post-period values
are shifted by the same window means; they are never re-meaned, and a
demeaning window that reaches into the post period is rejected.

A fit whose pre-period RMSPE is at most ``1e-6`` interpolates the treated unit
and is flagged; its post/pre RMSPE ratio is ``nan``. When the weights are not
certified unique, ``gap_interval`` bounds each post-year gap over the optimal
set (Abadie & L'Hour 2021).
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from typing import Literal

import pandas as pd

from cbdc_scm.scm.simplex import SimplexFit, gap_interval, simplex_lsq

__all__ = ["OutcomeOnlyResult", "demean", "fit_outcome_only"]

INTERPOLATION_RMSPE = 1e-6
"""A pre-period RMSPE at most this large counts as interpolation."""


@dataclass(frozen=True)
class OutcomeOnlyResult:
    """Result of :func:`fit_outcome_only`, on the (demeaned) fitting scale.

    - ``w``: the weights, indexed by donor;
    - ``synthetic``, ``gap``: the synthetic unit and treated minus synthetic,
      over the fit years followed by the post years;
    - ``pre_mspe``: the mean squared gap over the fit years;
    - ``post_pre_rmspe_ratio``: post-period RMSPE over pre-period RMSPE,
      ``nan`` when the fit interpolates;
    - ``fit``: the solver's result, with its certificates;
    - ``gap_interval``: per post year, the ``min`` and ``max`` of the gap over
      the optimal set, or ``None`` when the weights are certified unique;
    - ``interpolation``: pre-period RMSPE ``<= 1e-6``.
    """

    treated: Hashable
    donors: list
    w: pd.Series
    synthetic: pd.Series
    gap: pd.Series
    pre_mspe: float
    post_pre_rmspe_ratio: float
    fit: SimplexFit
    gap_interval: pd.DataFrame | None
    interpolation: bool


def demean(Y: pd.DataFrame, years: Sequence[int]) -> pd.DataFrame:
    """Subtract each column's mean over ``years`` from every row.

    Columns are units and the index is years.
    """
    return Y - Y.loc[list(years)].mean()


_demean = demean  # fit_outcome_only's ``demean`` argument shadows the function


def fit_outcome_only(
    Y_raw: pd.DataFrame,
    treated: Hashable,
    donors: Sequence[Hashable],
    fit_years: Sequence[int],
    post_years: Sequence[int],
    demean: Sequence[int] | Literal["fit", "none"] = "fit",
) -> OutcomeOnlyResult:
    """Fit the outcome-only synthetic control of ``treated`` on ``donors``.

    ``Y_raw`` is years x units. ``demean="fit"`` demeans over ``fit_years``, a
    sequence of years demeans over those years and ``"none"`` fits the levels
    (plain SC). Raises ``ValueError`` if an outcome of ``treated`` or a donor is
    missing in a fit, post or demeaning year (pandas would skip it), or if the
    demeaning window includes a post year.
    """
    donors = list(donors)
    pre, post = list(fit_years), list(post_years)
    if isinstance(demean, str) and demean not in ("fit", "none"):
        raise ValueError(f"demean must be 'fit', 'none' or years, not {demean!r}")
    window = pre if demean == "fit" else None if demean == "none" else list(demean)
    if window is not None and set(window) & set(post):
        raise ValueError(f"demeaning window {window} includes post years {post}")
    years = list(dict.fromkeys(pre + post + (window or [])))
    observed = Y_raw.loc[years, [treated, *donors]]
    missing = {
        unit: column.index[column.isna()].tolist()
        for unit, column in observed.items()
        if column.isna().any()
    }
    if missing:
        raise ValueError(
            f"missing outcomes (unit: years): {missing}; keep the units with data "
            "in every fit, post and demeaning year "
            "(cbdc_scm.scm.inference.balanced_units)"
        )
    Y = Y_raw if window is None else _demean(Y_raw, window)

    B = Y.loc[pre, donors].to_numpy()
    fit = simplex_lsq(B, Y.loc[pre, treated].to_numpy())
    w = pd.Series(fit.w, index=donors)
    synthetic = Y.loc[pre + post, donors] @ w
    gap = Y.loc[pre + post, treated] - synthetic

    pre_mspe = float((gap.loc[pre] ** 2).mean())
    interpolation = math.sqrt(pre_mspe) <= INTERPOLATION_RMSPE
    ratio = math.nan
    if not interpolation:
        ratio = math.sqrt(float((gap.loc[post] ** 2).mean()) / pre_mspe)

    interval = None
    if not fit.certified_unique:
        # gap_interval bounds the synthetic Ypost @ w; the gap's bounds swap.
        bounds = gap_interval(B, fit.w, Y.loc[post, donors].to_numpy())
        treated_post = Y.loc[post, treated].to_numpy()
        interval = pd.DataFrame(
            {"min": treated_post - bounds[:, 1], "max": treated_post - bounds[:, 0]},
            index=post,
        )

    return OutcomeOnlyResult(
        treated=treated,
        donors=donors,
        w=w,
        synthetic=synthetic,
        gap=gap,
        pre_mspe=pre_mspe,
        post_pre_rmspe_ratio=ratio,
        fit=fit,
        gap_interval=interval,
        interpolation=interpolation,
    )
