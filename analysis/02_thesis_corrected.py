# SPDX-License-Identifier: GPL-2.0-only
"""Analysis 02: the corrected thesis estimate on the frozen thesis data.

The outcome-only demeaned synthetic control (spec §2b): the Bahamas' deposit
rate, demeaned by each unit's 2010-2020 mean, fitted on the 15 thesis donors
over 2010-2020, with gaps for 2021-2023. Inference (spec §6C): placebos in
space, leave-one-out, in-time placebos with a fake treatment in 2016 and in
2017, a 2014-2020 window demeaned over its own years, the donor-pool table
(spec §2c), and the solver certificates of the main, window, leave-one-out
and placebo fits.

Writes to ``<results>/thesis-corrected/``.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from cbdc_scm import offline, paths, plots
from cbdc_scm.scm.inference import (
    PlaceboTable,
    donor_pool_table,
    in_time_placebo,
    leave_one_out,
    oo_estimator,
    placebo_in_space,
)
from cbdc_scm.scm.outcome_only import OutcomeOnlyResult, demean, fit_outcome_only
from cbdc_scm.tables import write_table

LABEL = "Corrected (2026): outcome-only demeaned synthetic control"
TREATED = "BS"
FIT_YEARS = range(2010, 2021)
POST_YEARS = range(2021, 2024)
WINDOW_YEARS = range(2014, 2021)
FAKE_YEARS = (2016, 2017)
ECCU = ["AG", "DM", "GD", "KN", "VC", "LC", "MS", "AI"]  # DCash
JAMDEX = ["JM"]
PEG = ["BB", "BZ", *ECCU]  # USD-peg donors
POOLS = {  # name: description
    "all15": "Thesis pool (all 15 donors)",
    "noDCash": "Without DCash (ECCU) donors",
    "noDCash_noJAMDEX": "Without DCash and JAM-DEX donors",
    "pegOnly": "USD-peg donors only (BB, BZ, ECCU)",
    "pegTT": "USD-peg donors and TT",
}


def donor_pools(donors: list[str]) -> dict[str, list[str]]:
    """The five donor pools of spec §2c, keyed as ``POOLS``."""
    no_dcash = [d for d in donors if d not in ECCU]
    return {
        "all15": donors,
        "noDCash": no_dcash,
        "noDCash_noJAMDEX": [d for d in no_dcash if d not in JAMDEX],
        "pegOnly": PEG,
        "pegTT": [*PEG, "TT"],
    }


def post_gaps(gap: pd.Series, years) -> dict[str, float]:
    return {f"gap_{year}": gap.loc[year] for year in years}


def placebo_ranking(placebo: PlaceboTable, fits: dict) -> pd.DataFrame:
    """By ranked unit: pre-MSPE, post/pre RMSPE ratio and the ratio's rank (1
    is the largest), with n, p = rank / n (the p if that unit were the treated
    one) and the floor 1 / n."""
    rank = placebo.ratios.rank(ascending=False, method="max").astype(int)
    table = pd.DataFrame(
        {
            "pre_mspe": {u: fits[u].pre_mspe for u in placebo.ratios.index},
            "ratio": placebo.ratios,
            "rank": rank,
            "n": placebo.n,
            "p": rank / placebo.n,
            "p_floor": placebo.p_floor,
        }
    )
    return table.rename_axis("unit").sort_values("rank")


def loo_table(loo: dict, weights: pd.Series) -> pd.DataFrame:
    rows = [
        {
            "dropped": donor,
            "weight": weights[donor],
            "pre_mspe": fit.pre_mspe,
            **post_gaps(fit.gap, POST_YEARS),
        }
        for donor, fit in loo.items()
    ]
    return pd.DataFrame(rows)


def in_time_table(in_time: dict) -> pd.DataFrame:
    rows = [
        {
            "fake_year": year,
            "fit_start": FIT_YEARS[0],
            "fit_end": year - 1,
            "max_abs_gap": r.max_abs_gap,
            "interpolation": r.interpolation,
            **post_gaps(r.gap, r.gap.index),
        }
        for year, r in in_time.items()
    ]
    return pd.DataFrame(rows)


def window_table(window: OutcomeOnlyResult) -> pd.DataFrame:
    row = {
        "fit_start": WINDOW_YEARS[0],
        "fit_end": WINDOW_YEARS[-1],
        "demean_start": WINDOW_YEARS[0],
        "demean_end": WINDOW_YEARS[-1],
        "pre_mspe": window.pre_mspe,
        **post_gaps(window.gap, POST_YEARS),
    }
    return pd.DataFrame([row])


def pool_table(pools: pd.DataFrame) -> pd.DataFrame:
    table = pools.assign(p_floor=1 / pools["n"]).rename_axis("pool")
    table.insert(0, "description", table.index.map(POOLS))
    return table


def certificates(fits: dict[str, OutcomeOnlyResult]) -> pd.DataFrame:
    """The solver's KKT residuals, uniqueness and the interpolation flag per fit."""
    rows = [
        {
            "fit": name,
            "certified_unique": f.fit.certified_unique,
            **f.fit.kkt,
            "interpolation": f.interpolation,
        }
        for name, f in fits.items()
    ]
    return pd.DataFrame(rows)


def main(results_dir: Path | None = None) -> None:
    offline.enforce()
    root = paths.RESULTS if results_dir is None else Path(results_dir)
    out = root / "thesis-corrected"
    out.mkdir(parents=True, exist_ok=True)

    thesis = pd.read_csv(paths.THESIS_CSV)
    Y = thesis.pivot(index="year", columns="country", values="FIDR_PA")
    units = list(Y.columns)
    donors = [u for u in units if u != TREATED]
    estimator = oo_estimator(Y, FIT_YEARS, POST_YEARS)

    # Every unit fitted as treated on all the others, for the placebo figure
    # and the certificates; placebo_in_space ranks them.
    fits = {u: estimator(u, [v for v in units if v != u]) for u in units}
    main_fit = fits[TREATED]
    placebo = placebo_in_space(estimator, units, TREATED, FIT_YEARS, POST_YEARS)
    loo = leave_one_out(estimator, TREATED, donors, main_fit.w)
    loo = dict(sorted(loo.items(), key=lambda item: -main_fit.w[item[0]]))
    # demean="fit": the window is demeaned over its own years, 2014-2020.
    window = fit_outcome_only(Y, TREATED, donors, WINDOW_YEARS, POST_YEARS)
    in_time = {
        year: in_time_placebo(Y, TREATED, donors, year, fit_start=FIT_YEARS[0])
        for year in FAKE_YEARS
    }
    pools = donor_pool_table(Y, TREATED, donor_pools(donors), FIT_YEARS, POST_YEARS)

    gaps = pd.DataFrame(
        {
            "treated": demean(Y, FIT_YEARS)[TREATED],
            "synthetic": main_fit.synthetic,
            "gap": main_fit.gap,
        }
    ).rename_axis("year")
    ranking = placebo_ranking(placebo, fits)
    pools = pool_table(pools)
    tables = {
        "weights": main_fit.w.rename_axis("unit").rename("weight").reset_index(),
        "gaps": gaps.reset_index(),
        "placebo": ranking.reset_index(),
        "loo": loo_table(loo, main_fit.w),
        "in_time": in_time_table(in_time),
        "window_2014": window_table(window),
        "donor_pools": pools.reset_index(),
        "certificates": certificates(
            {
                "main": main_fit,
                "window_2014": window,
                **{f"loo_{d}": f for d, f in loo.items()},
                **{f"placebo_{u}": f for u, f in fits.items() if u != TREATED},
            }
        ),
    }
    for name, table in tables.items():
        write_table(table, out, name)

    post_start = POST_YEARS[0]
    placebo_gaps = pd.DataFrame({u: f.gap for u, f in fits.items()})
    loo_gaps = {d: f.gap for d, f in loo.items()}
    with plots.style():
        figures = {
            "path_and_gap": plots.path_and_gap(gaps, post_start, label=LABEL),
            "placebos": plots.placebos(
                placebo_gaps, ranking, TREATED, post_start, label=LABEL
            ),
            "loo": plots.loo(main_fit.gap, loo_gaps, post_start, label=LABEL),
            "donor_pools": plots.donor_pools(
                main_fit.w,
                [*ECCU, *JAMDEX],
                pools.set_index("description"),
                label=LABEL,
            ),
        }
        for name, fig in figures.items():
            plots.save(fig, out, name)


if __name__ == "__main__":
    main()
