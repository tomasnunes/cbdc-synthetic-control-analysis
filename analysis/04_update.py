# SPDX-License-Identifier: GPL-2.0-only
"""Analysis 04: the post-thesis update on the rebuilt panel.

Reads the panel that analysis 03 writes (``paths.PANEL``) and the frozen
thesis CSV, and writes to ``<results>/update/`` (``docs/methodology.md``, the
update):

- ``weights``: ``fixed_to_2024``, the 2010-2020 outcome-only weights on the 14
  donors with deposit data in every year 2010-2024. BB, which has none after
  2022, has weight 0 in the thesis pool's fit, so these are the lead weights.
  ``refit_2025`` and ``refit_2025_without_TT`` are the 2025 refit's.
- ``gaps``: the gap for 2021-2024 with the 2010-2020 weights held fixed. There
  is no 2025 row: DO and FJ (weight .116) have no 2025 value.
- ``refit_2025``: the 2025 refit sensitivity, weights refitted on the 12
  donors with data in every year 2010-2025, with and without TT (its 2025
  value averages two months).
- ``placebo_2024``, ``placebo_2025``: the Bahamas' placebo-in-space rank in
  the balanced pool (the units with deposit data in every year 2010 to the end
  year), every placebo refitted. Beside it are the frozen thesis (p = 0.125,
  N = 16) and the frozen data on the balanced pool's units, which shows the
  pool effect of dropping units on its own. ``excluded`` names the units
  whose fit interpolates, which are left out of the ranking.
  ``placebo_2025`` adds the rank without TT, a pool sensitivity (TT's 2025
  value averages two months, but TT leaves every year).
- ``loo``, ``in_time``: leave-one-out and in-time placebos (2016, 2017) for
  the fixed-weight fit.

An annual value that averages fewer than 12 monthly observations enters the
fits like any other but is flagged in every table that uses it, and the 2025
placebo rank, where TT's two-month value is in the pool, is also given without
TT. Gap tables carry, per year, ``n_months``: the fewest monthly observations
behind the Bahamas' value or a positive-weight donor's, and ``partial``: those
values with fewer than 12. The placebo tables list the partial values of the
pool's units; the thesis CSV records no monthly coverage, so its rows have
none.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from cbdc_scm import offline, paths, plots
from cbdc_scm.data.panel import outcome_matrix
from cbdc_scm.scm.inference import (
    PlaceboTable,
    balanced_units,
    in_time_placebo,
    leave_one_out,
    oo_estimator,
    placebo_in_space,
)
from cbdc_scm.scm.outcome_only import OutcomeOnlyResult, demean
from cbdc_scm.tables import write_table
from cbdc_scm.thesis import FAKE_YEARS, FIT_YEARS, POST_YEARS, TREATED, outcomes

LABEL = "Update (2026): rebuilt panel to 2024, 2010-2020 weights held fixed"
REFIT_LABEL = "2025 refit sensitivity: weights refitted, not held fixed"
LABELS = {"refit_2025": REFIT_LABEL, "placebo_2025": REFIT_LABEL}  # by table
POST_START = POST_YEARS[0]
POST_2024 = range(POST_START, 2025)
POST_2025 = range(POST_START, 2026)


def partial_values(n_months: pd.DataFrame, units: list, years) -> str:
    """The values of ``units`` in ``years`` that average fewer than 12 monthly
    observations, as ``"TT 2024 (11 months)"``, joined by ``"; "``."""
    n = n_months.loc[list(years), units]
    return "; ".join(
        f"{unit} {year} ({n.at[year, unit]:.0f} months)"
        for year in n.index
        for unit in n.columns
        if n.at[year, unit] < 12
    )


def behind(fit: OutcomeOnlyResult) -> list:
    """The units whose values enter ``fit``'s gap: the treated unit and the
    donors with positive weight."""
    return [fit.treated, *fit.w.index[fit.w > 0]]


def gap_rows(
    gap: pd.Series, units: list, n_months: pd.DataFrame, years, **columns
) -> pd.DataFrame:
    """One row per year in ``years``: the constant ``columns``, the year, the
    gap, and the coverage of the values of ``units`` behind it."""
    years = list(years)
    return pd.DataFrame(
        {
            **columns,
            "year": years,
            "gap": gap.loc[years].to_numpy(),
            "n_months": n_months.loc[years, units].min(axis=1).astype("Int64").array,
            "partial": [partial_values(n_months, units, [year]) for year in years],
        }
    )


def weights_table(fixed: OutcomeOnlyResult, refits: dict) -> pd.DataFrame:
    weights = pd.DataFrame(
        {
            "fixed_to_2024": fixed.w,
            "refit_2025": refits["all_donors"].w,
            "refit_2025_without_TT": refits["without_TT"].w,
        }
    )
    return weights.rename_axis("unit").reset_index()


def gaps_table(
    fixed: OutcomeOnlyResult, path: pd.DataFrame, n_months: pd.DataFrame
) -> pd.DataFrame:
    """The fixed-weight gap per post year, with the Bahamas and its synthetic."""
    gaps = gap_rows(fixed.gap, behind(fixed), n_months, POST_2024)
    gaps.insert(1, "treated", path.loc[list(POST_2024), "treated"].to_numpy())
    gaps.insert(2, "synthetic", path.loc[list(POST_2024), "synthetic"].to_numpy())
    return gaps


def refit_table(refits: dict, n_months: pd.DataFrame) -> pd.DataFrame:
    rows = [
        gap_rows(
            fit.gap,
            behind(fit),
            n_months,
            POST_2025,
            variant=name,
            donors=len(fit.donors),
            pre_mspe=fit.pre_mspe,
        )
        for name, fit in refits.items()
    ]
    return pd.concat(rows, ignore_index=True)


def loo_table(loo: dict, weights: pd.Series, n_months: pd.DataFrame) -> pd.DataFrame:
    rows = [
        gap_rows(
            fit.gap,
            behind(fit),
            n_months,
            POST_2024,
            dropped=donor,
            weight=weights[donor],
            pre_mspe=fit.pre_mspe,
        )
        for donor, fit in loo.items()
    ]
    return pd.concat(rows, ignore_index=True)


def in_time_table(in_time: dict, n_months: pd.DataFrame) -> pd.DataFrame:
    rows = [
        gap_rows(
            r.gap,
            [TREATED, *r.w.index[r.w > 0]],
            n_months,
            r.gap.index,
            fake_year=year,
            fit_end=year - 1,
            max_abs_gap=r.max_abs_gap,
            interpolation=r.interpolation,
        )
        for year, r in in_time.items()
    ]
    return pd.concat(rows, ignore_index=True)


def placebos(Y: pd.DataFrame, units: list, post_years: range) -> PlaceboTable:
    """The Bahamas' placebo-in-space ranking among ``units``, each refitted on
    the others."""
    estimator = oo_estimator(Y, FIT_YEARS, post_years)
    return placebo_in_space(estimator, units, TREATED, FIT_YEARS, post_years)


def placebo_row(t: PlaceboTable, post_years: range) -> dict:
    """The Bahamas' post/pre RMSPE ratio and rank in ``t``; ``ranked_above``
    lists the units whose ratio is at least the Bahamas', ``excluded`` the
    units whose fit interpolates."""
    above = t.ratios[t.ratios >= t.ratios[TREATED]].drop(TREATED)
    return {
        "post_end": post_years[-1],
        "units": len(t.pre_mspe),
        "ratio": t.ratios[TREATED],
        "rank": t.rank,
        "n": t.n,
        "p": t.p,
        "p_floor": t.p_floor,
        "ranked_above": " ".join(above.sort_values(ascending=False).index),
        "excluded": " ".join(t.excluded),
    }


def placebo_table(
    rebuilt: PlaceboTable,
    frozen: dict,
    Y_thesis: pd.DataFrame,
    n_months: pd.DataFrame,
    end: int,
    without_tt: PlaceboTable | None = None,
) -> pd.DataFrame:
    """The Bahamas' placebo rank in the balanced pool through ``end``
    (``rebuilt``), beside the frozen thesis (``frozen``, a :func:`placebo_row`)
    and the frozen data on the same units; then, if given, the rank in that
    pool without TT (``without_tt``)."""
    units = list(rebuilt.fits)
    dropped_units = [u for u in Y_thesis.columns if u not in units]
    dropped, named = " ".join(dropped_units), ", ".join(dropped_units)
    post = range(POST_START, end + 1)
    same = placebo_row(placebos(Y_thesis, units, POST_YEARS), POST_YEARS)
    n_ref, n = frozen["n"], same["n"]
    rows = [
        {
            "sample": "frozen_thesis",
            "data": "thesis CSV",
            "dropped": "",
            **frozen,
            "partial": "",
            "pool_effect_note": (
                f"Reference: the frozen thesis data and pool, {n_ref} units, "
                f"post-period {POST_START}-{POST_YEARS[-1]}."
            ),
        },
        {
            "sample": "frozen_balanced_units",
            "data": "thesis CSV",
            "dropped": dropped,
            **same,
            "partial": "",
            "pool_effect_note": (
                f"Frozen thesis data without {named}: only units differ from "
                f"the reference, so any change in p from it is a pool effect "
                f"(N {n_ref} to {n}, floor {1 / n_ref:.4f} to {1 / n:.4f})."
            ),
        },
        {
            "sample": "rebuilt_balanced",
            "data": "rebuilt panel",
            "dropped": dropped,
            **placebo_row(rebuilt, post),
            "partial": partial_values(n_months, units, post),
            "pool_effect_note": (
                f"Rebuilt panel, post-period {POST_START}-{end}: the {len(units)} units "
                f"with deposit data in every year {FIT_YEARS[0]}-{end} ({named} "
                f"dropped as donor and placebo), every placebo refitted. Any "
                f"change in p from the reference combines the pool effect of "
                f"dropping units (row above) with the rebuilt data and years."
            ),
        },
    ]
    if without_tt is not None:
        rows.append(
            {
                "sample": "rebuilt_balanced_without_TT",
                "data": "rebuilt panel",
                "dropped": f"{dropped} TT",
                **placebo_row(without_tt, post),
                "partial": partial_values(n_months, list(without_tt.fits), post),
                "pool_effect_note": (
                    f"The row above without TT (its {end} value averages "
                    f"{n_months.at[end, 'TT']:.0f} months): a pool sensitivity, "
                    f"since TT leaves every year, not only {end}."
                ),
            }
        )
    return pd.DataFrame(rows)


def main(results_dir: Path | None = None) -> None:
    offline.enforce()
    root = paths.RESULTS if results_dir is None else Path(results_dir)
    out = root / "update"
    out.mkdir(parents=True, exist_ok=True)

    panel = pd.read_csv(paths.panel_csv(results_dir))
    Y, n_months = outcome_matrix(panel), outcome_matrix(panel, values="n_months")
    Y_thesis = outcomes(pd.read_csv(paths.THESIS_CSV))

    units_2024 = balanced_units(Y, FIT_YEARS[0], 2024)
    donors_2024 = [u for u in units_2024 if u != TREATED]
    estimator_2024 = oo_estimator(Y, FIT_YEARS, POST_2024)
    fixed = estimator_2024(TREATED, donors_2024)

    donors_2025 = [u for u in balanced_units(Y, FIT_YEARS[0], 2025) if u != TREATED]
    estimator_2025 = oo_estimator(Y, FIT_YEARS, POST_2025)
    refits = {
        "all_donors": estimator_2025(TREATED, donors_2025),
        "without_TT": estimator_2025(TREATED, [d for d in donors_2025 if d != "TT"]),
    }

    loo = leave_one_out(estimator_2024, TREATED, donors_2024, fixed.w)
    loo = dict(sorted(loo.items(), key=lambda item: -fixed.w[item[0]]))
    in_time = {
        y: in_time_placebo(Y, TREATED, donors_2024, y, fit_start=FIT_YEARS[0])
        for y in FAKE_YEARS
    }
    frozen = placebo_row(
        placebos(Y_thesis, list(Y_thesis.columns), POST_YEARS), POST_YEARS
    )
    rebuilt = {
        end: placebos(
            Y, balanced_units(Y, FIT_YEARS[0], end), range(POST_START, end + 1)
        )
        for end in (2024, 2025)
    }
    units_2025 = list(rebuilt[2025].fits)
    without_tt = placebos(Y, [u for u in units_2025 if u != "TT"], POST_2025)

    path = pd.DataFrame(
        {
            "treated": demean(Y, FIT_YEARS)[TREATED],
            "synthetic": fixed.synthetic,
            "gap": fixed.gap,
        }
    ).loc[fixed.gap.index]
    tables = {
        "weights": weights_table(fixed, refits),
        "gaps": gaps_table(fixed, path, n_months),
        "refit_2025": refit_table(refits, n_months),
        **{
            f"placebo_{end}": placebo_table(
                t,
                frozen,
                Y_thesis,
                n_months,
                end,
                without_tt=without_tt if end == 2025 else None,
            )
            for end, t in rebuilt.items()
        },
        "loo": loo_table(loo, fixed.w, n_months),
        "in_time": in_time_table(in_time, n_months),
    }
    for name, table in tables.items():
        write_table(table, out, name, label=LABELS.get(name))

    placebo_gaps = pd.DataFrame({u: f.gap for u, f in rebuilt[2024].fits.items()})
    row = tables["placebo_2024"].set_index("sample").loc["rebuilt_balanced"]
    with plots.style():
        figures = {
            "path_and_gap": plots.path_and_gap(path, POST_START, label=LABEL),
            "placebos_2024": plots.placebos(
                placebo_gaps,
                pd.DataFrame([row], index=[TREATED]),
                TREATED,
                POST_START,
                label=f"Update (2026): rebuilt panel to 2024, balanced pool "
                f"without {row['dropped']}, every placebo refitted",
            ),
            "loo": plots.loo(
                fixed.gap,
                {d: f.gap for d, f in loo.items()},
                POST_START,
                label=LABEL,
            ),
        }
        for name, fig in figures.items():
            plots.save(fig, out, name)


if __name__ == "__main__":
    main()
