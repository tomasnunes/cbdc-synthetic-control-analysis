# SPDX-License-Identifier: GPL-2.0-only
"""Analysis 05: robustness of the corrected estimate on the frozen thesis data.

- ``adh_levels``: ADH with the covariates in levels under the missing-data
  rules A and B (``docs/methodology.md``). The nested-V numbers come from R
  (``make r-robustness``, ``tests/fixtures/robustness_levels.json``) and are
  verified here by ``synth()`` at R's V (``max_dw_at_r_v``). Each rule sits
  next to the outcome-only fit on the same donors, which separates the effect
  of the method from that of the smaller pool. The run that keeps the 0.0
  placeholders as data is reported once, labelled invalid.
- ``cross_validation``: train 2010-2015, validate 2016-2020, with the outcome
  demeaned over the training years and the covariates, in levels, averaged
  over them.
- ``demeaning_variants``: demeaned over the fit window (the lead) and not
  demeaned (plain SC).
- ``windows``: fits starting 2010 to 2016 and ending 2020, each demeaned over
  its own years.
- ``launch_timing``: the lead without 2020, the launch year: fitted and
  demeaned over 2010-2019, post-period 2021-2023, with the Bahamas' placebo
  rank among the thesis pool's 16 units.
- ``theory``: R ``Synth`` with the 11 demeaned outcome lags as its only
  predictors (``robustness_theory.json``) against the outcome-only optimum.
  Within a relative MSPE gap of 1e-3 and max |dw| of 1e-2 it is a ``test`` of
  the equivalence, otherwise an ``illustration``.

Writes to ``<results>/robustness/``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from cbdc_scm import offline, paths
from cbdc_scm.scm import hexio
from cbdc_scm.scm.inference import oo_estimator, placebo_in_space
from cbdc_scm.scm.outcome_only import fit_outcome_only
from cbdc_scm.scm.synth_r.synth import synth
from cbdc_scm.tables import write_table
from cbdc_scm.thesis import FIT_YEARS, POST_YEARS, TREATED, outcomes

TRAIN_YEARS = range(2010, 2016)
VALIDATION_YEARS = range(2016, 2021)
WINDOW_STARTS = range(2010, 2017)
LAUNCH_FIT_YEARS = range(2010, 2020)  # 2020, the launch year, in neither window
OPTIMIZERS = ("default", "All")
NOTES = {
    "rule_A": "Rule A: all 9 covariates; MS, AI, DO dropped",
    "rule_B": "Rule B: 7 covariates (no T-bill, no bank premium); MS, AI dropped",
    "as_is": "invalid: placeholders treated as data",
}
RULES = ("rule_A", "rule_B")  # each reported next to outcome-only on its donors
THEORY_REL_MSPE = 1e-3
THEORY_MAX_DW = 1e-2
MATRICES = ("X1", "X0", "Z1", "Z0", "Y1plot", "Y0plot")


def post_gaps(gap: pd.Series) -> dict[str, float]:
    return {f"gap_{year}": gap.loc[year] for year in POST_YEARS}


def windows_of(demean: range | None, fit: range) -> dict[str, float]:
    return {
        "demean_start": demean[0] if demean else np.nan,
        "demean_end": demean[-1] if demean else np.nan,
        "fit_start": fit[0],
        "fit_end": fit[-1],
    }


def r_gap(case: dict, run: dict) -> pd.Series:
    return pd.Series(run["gap"], index=case["plot_years"])


def max_dw_at_r_v(case: dict, run: dict) -> float:
    """max |W - W_R| for ``synth()`` on the case's matrices at R's V."""
    result = synth(**{m: case[m] for m in MATRICES}, custom_v=run["solution_v"])
    return float(np.max(np.abs(result.solution_w - run["solution_w"])))


def mspe(gap: pd.Series, years: range) -> float:
    return float((gap.loc[list(years)] ** 2).mean())


def weight_columns(w: pd.Series, donors15: list[str]) -> dict[str, float]:
    """A ``w_<donor>`` column per thesis donor, NaN for donors outside the pool."""
    return {f"w_{d}": w.get(d, np.nan) for d in donors15}


def adh_levels(Y: pd.DataFrame, cases: dict, donors15: list[str]) -> pd.DataFrame:
    def row(spec, estimator, optimizer, covariates, pre_mspe, gap, w, max_dw):
        return {
            "spec": spec,
            "estimator": estimator,
            "optimizer": optimizer,
            "covariates": covariates,
            "donors": len(w),
            **windows_of(FIT_YEARS, FIT_YEARS),
            "pre_mspe": pre_mspe,
            **post_gaps(gap),
            "max_dw_at_r_v": max_dw,
            "note": NOTES[spec],
            **weight_columns(w, donors15),
        }

    rows = []
    for spec in NOTES:
        case = cases[f"{spec}_full"]
        donors = case["control_names"]
        if spec in RULES:
            oo = fit_outcome_only(Y, TREATED, donors, FIT_YEARS, POST_YEARS)
            rows.append(
                row(spec, "outcome_only", "exact", 0, oo.pre_mspe, oo.gap, oo.w, np.nan)
            )
        for optimizer in OPTIMIZERS:
            run = case["runs"][optimizer]
            rows.append(
                row(
                    spec,
                    "adh_levels",
                    optimizer,
                    len(case["predictor_names"]),
                    run["loss_v"],
                    r_gap(case, run),
                    pd.Series(run["solution_w"], index=donors),
                    max_dw_at_r_v(case, run),
                )
            )
    return pd.DataFrame(rows)


def cross_validation(Y: pd.DataFrame, cases: dict, donors15: list[str]) -> pd.DataFrame:
    def row(estimator, donor_set, optimizer, donors, gap, max_dw):
        return {
            "estimator": estimator,
            "donor_set": donor_set,
            "optimizer": optimizer,
            "donors": len(donors),
            **windows_of(TRAIN_YEARS, TRAIN_YEARS),
            "train_mspe": mspe(gap, TRAIN_YEARS),
            "validation_mspe": mspe(gap, VALIDATION_YEARS),
            "max_dw_at_r_v": max_dw,
        }

    pools = {"all15": donors15, **{r: cases[f"{r}_cv"]["control_names"] for r in RULES}}
    rows = []
    for pool, donors in pools.items():
        fit = fit_outcome_only(Y, TREATED, donors, TRAIN_YEARS, VALIDATION_YEARS)
        rows.append(row("outcome_only", pool, "exact", donors, fit.gap, np.nan))
    for rule in RULES:
        case = cases[f"{rule}_cv"]
        for optimizer in OPTIMIZERS:
            run = case["runs"][optimizer]
            gap, max_dw = r_gap(case, run), max_dw_at_r_v(case, run)
            rows.append(
                row("adh_levels", rule, optimizer, case["control_names"], gap, max_dw)
            )
    return pd.DataFrame(rows)


def demeaning_variants(Y: pd.DataFrame, donors: list[str]) -> pd.DataFrame:
    rows = []
    for variant in ("fit", "none"):  # fit_outcome_only's demean argument
        fit = fit_outcome_only(Y, TREATED, donors, FIT_YEARS, POST_YEARS, variant)
        window = FIT_YEARS if variant == "fit" else None
        rows.append(
            {
                "variant": variant,
                **windows_of(window, FIT_YEARS),
                "donors": len(donors),
                "pre_mspe": fit.pre_mspe,
                **post_gaps(fit.gap),
            }
        )
    # Nullable integers, so the years of the undemeaned row print as blanks.
    return pd.DataFrame(rows).astype({"demean_start": "Int64", "demean_end": "Int64"})


def windows(Y: pd.DataFrame, donors: list[str]) -> pd.DataFrame:
    rows = []
    for start in WINDOW_STARTS:
        years = range(start, FIT_YEARS[-1] + 1)
        fit = fit_outcome_only(Y, TREATED, donors, years, POST_YEARS)
        rows.append(
            {
                **windows_of(years, years),
                "donors": len(donors),
                "pre_mspe": fit.pre_mspe,
                "certified_unique": fit.fit.certified_unique,
                "interpolation": fit.interpolation,
                **post_gaps(fit.gap),
            }
        )
    return pd.DataFrame(rows)


def launch_timing(Y: pd.DataFrame, donors: list[str]) -> pd.DataFrame:
    estimator = oo_estimator(Y, LAUNCH_FIT_YEARS, POST_YEARS)
    units = [TREATED, *donors]
    placebo = placebo_in_space(estimator, units, TREATED, LAUNCH_FIT_YEARS, POST_YEARS)
    fit = placebo.fits[TREATED]
    row = {
        **windows_of(LAUNCH_FIT_YEARS, LAUNCH_FIT_YEARS),
        "post_start": POST_YEARS[0],
        "post_end": POST_YEARS[-1],
        "donors": len(donors),
        "pre_mspe": fit.pre_mspe,
        "certified_unique": fit.fit.certified_unique,
        **post_gaps(fit.gap),
        "rank": placebo.rank,
        "n": placebo.n,
        "p": placebo.p,
        "p_floor": placebo.p_floor,
    }
    return pd.DataFrame([row])


def theory_role(rel: float, dw: float) -> str:
    """``test`` within a relative MSPE gap of 1e-3 and a max |dw| of 1e-2,
    otherwise ``illustration``."""
    if rel <= THEORY_REL_MSPE and dw <= THEORY_MAX_DW:
        return "test"
    return "illustration"


def theory(Y: pd.DataFrame, fx: dict, donors15: list[str]) -> pd.DataFrame:
    run = fx["runs"]["All"]
    donors = fx["control_names"]
    w = pd.Series(run["solution_w"], index=donors)
    oo = fit_outcome_only(Y, TREATED, donors, FIT_YEARS, POST_YEARS)
    rel = (run["loss_v"] - oo.pre_mspe) / oo.pre_mspe
    dw = float((w - oo.w).abs().max())
    row = {
        "estimator": "adh_outcome_lags",
        "optimizer": "All",
        "donors": len(donors),
        **windows_of(FIT_YEARS, FIT_YEARS),
        "pre_mspe": run["loss_v"],
        "outcome_only_pre_mspe": oo.pre_mspe,
        "rel_mspe_gap": rel,
        "max_abs_dw": dw,
        "role": theory_role(rel, dw),
        **post_gaps(r_gap(fx, run)),
        "max_dw_at_r_v": max_dw_at_r_v(fx, run),
        **weight_columns(w, donors15),
    }
    return pd.DataFrame([row])


def main(results_dir: Path | None = None) -> None:
    offline.enforce()
    root = paths.RESULTS if results_dir is None else Path(results_dir)
    out = root / "robustness"
    out.mkdir(parents=True, exist_ok=True)

    thesis = pd.read_csv(paths.THESIS_CSV)
    Y = outcomes(thesis)
    donors = [u for u in thesis["country"].unique() if u != TREATED]
    levels = hexio.load(paths.FIXTURES / "robustness_levels.json")["cases"]
    theory_fx = hexio.load(paths.FIXTURES / "robustness_theory.json")

    tables = {
        "adh_levels": adh_levels(Y, levels, donors),
        "cross_validation": cross_validation(Y, levels, donors),
        "demeaning_variants": demeaning_variants(Y, donors),
        "windows": windows(Y, donors),
        "launch_timing": launch_timing(Y, donors),
        "theory": theory(Y, theory_fx, donors),
    }
    for name, table in tables.items():
        write_table(table, out, name)


if __name__ == "__main__":
    main()
