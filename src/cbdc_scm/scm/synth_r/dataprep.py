# SPDX-License-Identifier: GPL-2.0-only
# Synth 1.1-8:
#   Copyright (C) Jens Hainmueller and Alexis Diamond
# Python translation, modified 2026. Copyright (C) 2026 Tomás Nunes.
# Ported from Synth 1.1-8: R/dataprep.R and R/spec.pred.func.R.
"""``Synth::dataprep()``: the matrices ``synth()`` consumes, from a long panel.

- X1 (k) and X0 (k x J): treated and control predictors;
- Z1 (T0) and Z0 (T0 x J): pre-period outcomes in the outer loss;
- Y1plot (T) and Y0plot (T x J): outcome paths for plots and gaps.

Behaviour reproduced from the R code:

- The panel is sorted by (unit, time), so controls appear in ascending unit-id
  order whatever order ``controls_identifier`` gives. R labels Z0 and Y0plot
  columns with ``controls.identifier`` as given, which mislabels them when it
  is unsorted; the positions are always sorted and ``synth()`` uses those.
- The panel must be balanced over the treated and control units.
- Ordinary predictors: mean over ``time_predictors_prior`` with NAs dropped
  (``na.rm = TRUE``); a predictor that is NA in every prior period is an
  error. R applies ``predictors.op`` to the treated unit but always ``mean``
  to the controls, so only ``"mean"`` is accepted.
- Special predictors ``(variable, periods, op)``: ``op`` is applied with
  ``na.rm = TRUE`` when more than one period is given, otherwise the raw value
  is used. Rows are named ``special.<var>.<first>.<last>`` or
  ``special.<var>.<period>``. Only ``op = "mean"`` is ported; any other op
  that would be applied raises ``NotImplementedError``.
- Z1, Z0 and Y1plot must have no NA; Y0plot is not checked, as in R.

Means use R's two-pass algorithm (:func:`.rnum.r_mean`), so on the same
doubles X0 and X1 equal R's bit for bit. Read the CSV with
:func:`.rnum.read_csv_like_r` to get the doubles R's ``read.csv`` gives.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .rnum import r_mean


@dataclass
class DataPrep:
    X0: np.ndarray
    X1: np.ndarray
    Z0: np.ndarray
    Z1: np.ndarray
    Y0plot: np.ndarray
    Y1plot: np.ndarray
    predictor_names: list[str]
    treated_id: int
    control_ids: list[int]
    optimize_years: list[int]
    plot_years: list[int]
    unit_names: dict[int, str] = field(default_factory=dict)


def _fmt_time(t) -> str:
    """A period as R's ``paste()`` prints a number (15 significant digits)."""
    return format(float(t), ".15g")


def _is_numeric_column(foo: pd.DataFrame, column) -> bool:
    return column in foo.columns and pd.api.types.is_numeric_dtype(foo[column])


def _special_op(op: str, values: np.ndarray, label: str) -> float:
    if op != "mean":
        raise NotImplementedError(
            f"special predictor {label}: op {op!r} is not ported; only 'mean' is"
        )
    return r_mean(values)


def dataprep(
    foo: pd.DataFrame,
    *,
    predictors: Sequence[str] | None = None,
    predictors_op: str = "mean",
    special_predictors: Sequence | None = None,
    dependent: str | None = None,
    unit_variable: str | None = None,
    time_variable: str | None = None,
    treatment_identifier=None,
    controls_identifier: Sequence | None = None,
    time_predictors_prior: Sequence | None = None,
    time_optimize_ssr: Sequence | None = None,
    time_plot: Sequence | None = None,
    unit_names_variable: str | None = None,
) -> DataPrep:
    """``Synth::dataprep`` with R's argument names, dots replaced by underscores."""
    if time_plot is None:
        time_plot = time_optimize_ssr
    if not isinstance(foo, pd.DataFrame):
        raise TypeError("No data.frame supplied in foo.")
    for col in (unit_variable, time_variable):
        if not _is_numeric_column(foo, col):
            raise ValueError(f"{col} not found as numeric variable in foo.")
    if predictors_op != "mean" and predictors:
        # R applies predictors.op to X1 but mean to X0
        # (sapply(X0, apply, 2, mean, na.rm = TRUE)); only "mean" is consistent.
        raise NotImplementedError(
            "only predictors_op='mean' is supported (R uses mean for X0 regardless)"
        )

    units = set(foo[unit_variable].unique())
    if treatment_identifier not in units:
        raise ValueError("treated unit not found in unit.variable.")
    controls = list(controls_identifier)
    if len(controls) < 2:
        raise ValueError("please specify at least two control units")
    if len(set(controls)) != len(controls):
        raise ValueError("duplicate control units in controls.identifier")
    for cu in controls:
        if cu not in units:
            raise ValueError(f"control unit {cu} not found in unit.variable")
    if treatment_identifier in controls:
        raise ValueError("treated unit among controls")

    foo = foo.copy()
    foo[time_variable] = pd.to_numeric(foo[time_variable])
    foo[unit_variable] = pd.to_numeric(foo[unit_variable])
    foo = foo.sort_values([unit_variable, time_variable], kind="mergesort")
    foo = foo.reset_index(drop=True)
    sub = foo[foo[unit_variable].isin([treatment_identifier, *controls])]
    counts = sub.groupby([unit_variable, time_variable]).size()
    grid = pd.MultiIndex.from_product(
        [sorted(sub[unit_variable].unique()), sorted(sub[time_variable].unique())]
    )
    if (counts.reindex(grid).fillna(0) != 1).any():
        raise ValueError(
            "Your panel, as described by unit.variable and time.variable, is unbalanced."
        )

    times_avail = set(foo[time_variable].unique())
    for label, tl in (
        ("predictors.prior", time_predictors_prior),
        ("optimize.ssr", time_optimize_ssr),
        ("plot", time_plot),
    ):
        if tl is None or len(tl) < 1:
            raise ValueError(f"time {label} missing")
        if len(set(tl)) != len(tl):
            raise ValueError(f"duplicates in time {label}")
        for p in tl:
            if p not in times_avail:
                raise ValueError(
                    f"time period {p} from time.{label} not found in time.variable"
                )

    controls_sorted = sorted(controls)
    tr = foo[foo[unit_variable] == treatment_identifier]
    co = {cu: foo[foo[unit_variable] == cu] for cu in controls_sorted}

    def values(frame: pd.DataFrame, times, column: str) -> np.ndarray:
        return frame[frame[time_variable].isin(set(times))][column].to_numpy(float)

    rows_X0, rows_X1, names = [], [], []
    if predictors:
        if len(set(predictors)) != len(predictors):
            raise ValueError("duplicates found in predictors")
        for pv in predictors:
            if not _is_numeric_column(foo, pv):
                raise ValueError(f"predictor {pv} not found as numeric variable in foo")
            v1 = values(tr, time_predictors_prior, pv)
            if np.all(np.isnan(v1)):
                raise ValueError(
                    f"predictor {pv} has missing data for all periods in "
                    "time.predictors.prior"
                )
            x0 = []
            for cu in controls_sorted:
                v0 = values(co[cu], time_predictors_prior, pv)
                if np.all(np.isnan(v0)):
                    raise ValueError(
                        f"control unit: {cu}; predictor: {pv} has missing data for "
                        "all periods in time.predictors.prior"
                    )
                x0.append(r_mean(v0))
            rows_X1.append(r_mean(v1))
            rows_X0.append(x0)
            names.append(pv)

    for sp in special_predictors or []:
        if len(sp) != 3:
            raise ValueError(
                "special predictor requires (name, time periods, operation)"
            )
        sp_name, sp_time, sp_op = sp[0], list(np.atleast_1d(sp[1])), sp[2]
        if not _is_numeric_column(foo, sp_name):
            raise ValueError(
                f"special predictor named {sp_name} not found as numeric variable in foo"
            )
        if len(set(sp_time)) != len(sp_time) or len(sp_time) < 1:
            raise ValueError(f"special predictor {sp_name}: bad time periods")
        for p in sp_time:
            if p not in times_avail:
                raise ValueError(
                    f"special predictor {sp_name}: time period {p} not found in "
                    "time.variable"
                )
        if len(sp_time) > 1:
            label = (
                f"special.{sp_name}.{_fmt_time(sp_time[0])}.{_fmt_time(sp_time[-1])}"
            )
        else:
            label = f"special.{sp_name}.{_fmt_time(sp_time[0])}"
        v1 = values(tr, sp_time, sp_name)
        if np.all(np.isnan(v1)):
            raise ValueError(
                f"special predictor {label} has missing data for all periods"
            )
        x0 = []
        for cu in controls_sorted:
            v0 = values(co[cu], sp_time, sp_name)
            if np.all(np.isnan(v0)):
                raise ValueError(
                    f"control unit: {cu}; special predictor: {label} has missing data "
                    "for all periods"
                )
            x0.append(
                _special_op(sp_op, v0, label) if len(sp_time) > 1 else float(v0[0])
            )
        rows_X1.append(
            _special_op(sp_op, v1, label) if len(sp_time) > 1 else float(v1[0])
        )
        rows_X0.append(x0)
        names.append(label)

    if not names:
        raise ValueError(
            "No predictors specified. Please specify at least one predictor"
        )
    if not _is_numeric_column(foo, dependent):
        raise ValueError("dependent variable is missing or not numeric")

    opt_times = sorted(time_optimize_ssr)
    plot_times = sorted(time_plot)

    def outcome(frame: pd.DataFrame, times, what: str | None) -> np.ndarray:
        vals = frame.set_index(time_variable)[dependent].reindex(times).to_numpy(float)
        if what is not None and np.any(np.isnan(vals)):
            bad = [t for t, v in zip(times, vals) if np.isnan(v)]
            raise ValueError(
                f"{what}: dependent variable is missing for period(s) {bad}"
            )
        return vals

    Z1 = outcome(tr, opt_times, "treated unit")
    Z0 = np.column_stack(
        [outcome(co[cu], opt_times, f"control unit {cu}") for cu in controls_sorted]
    )
    Y1plot = outcome(tr, plot_times, "treated unit")
    # R does not check Y0plot for NA
    Y0plot = np.column_stack(
        [outcome(co[cu], plot_times, None) for cu in controls_sorted]
    )

    unit_names = {}
    if unit_names_variable is not None:
        for u in [treatment_identifier, *controls_sorted]:
            nm = foo.loc[foo[unit_variable] == u, unit_names_variable].unique()
            if len(nm) != 1:
                raise ValueError(
                    f"unit {u} refers to multiple names in unit.names.variable"
                )
            unit_names[u] = nm[0]

    return DataPrep(
        X0=np.array(rows_X0, dtype=float),
        X1=np.array(rows_X1, dtype=float),
        Z0=Z0,
        Z1=Z1,
        Y0plot=Y0plot,
        Y1plot=Y1plot,
        predictor_names=names,
        treated_id=treatment_identifier,
        control_ids=controls_sorted,
        optimize_years=opt_times,
        plot_years=plot_times,
        unit_names=unit_names,
    )
