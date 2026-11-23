# SPDX-License-Identifier: GPL-2.0-only
"""Analysis 01: the thesis as published, read from R and verified in Python.

The numbers come from R's record of the published runs
(``results/thesis-as-published/r/``, written by ``make r-record``): results
that need a search over V always come from R. Each of the 25 thesis cases is
then verified by the Python port of Synth at R's V, on the port's own
``dataprep`` of the thesis CSV (``verification.csv``).

Every table and figure carries ``LABEL``: the published predictors are zero up
to rounding, so V and W reflect floating-point noise (``degeneracy.csv``), and
small changes move the result (``fragility.csv``).

Writes to ``<results>/thesis-as-published/``.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from cbdc_scm import offline, paths, plots, specs
from cbdc_scm.scm import hexio
from cbdc_scm.scm.synth_r.dataprep import DataPrep, dataprep
from cbdc_scm.scm.synth_r.degeneracy import degenerate_predictors
from cbdc_scm.scm.synth_r.rnum import r_var, read_csv_like_r
from cbdc_scm.scm.synth_r.scaling import scale_predictors
from cbdc_scm.scm.synth_r.synth import synth
from cbdc_scm.tables import write_table

LABEL = "As published (2024): numerically degenerate specification"
FIT_YEARS = range(2010, 2021)
POST_YEARS = range(2021, 2024)
GAP_YEAR = POST_YEARS[-1]
# Donors that ran a CBDC in the post-period (spec §2c): the 8 ECCU members
# (DCash) and Jamaica (JAM-DEX).
CBDC_DONORS = ["AG", "DM", "GD", "KN", "VC", "LC", "MS", "AI", "JM"]


def case_dataprep(frame: pd.DataFrame, case: specs.CaseSpec) -> DataPrep:
    """The port's ``dataprep`` of a case, built as R builds it."""
    return dataprep(
        frame,
        predictors=case.predictors,
        predictors_op="mean",
        special_predictors=case.special_predictors or None,
        dependent=case.dependent,
        unit_variable=case.unit_variable,
        time_variable=case.time_variable,
        treatment_identifier=case.treated,
        controls_identifier=case.controls,
        time_predictors_prior=case.prior,
        time_optimize_ssr=case.optimize,
        time_plot=case.plot,
        unit_names_variable=case.unit_names_variable,
    )


def r_gap(record: dict, run: str = "All") -> pd.Series:
    return pd.Series(record["runs"][run]["gap"], index=record["plot_years"])


def verification(records: dict, datapreps: dict) -> pd.DataFrame:
    """Python ``synth()`` at R's V against R, per case and run: the largest
    differences in W and in the gaps, and the difference in loss_v."""
    rows = []
    for name, record in records.items():
        for run, r in record["runs"].items():
            py = synth(datapreps[name], custom_v=r["solution_v"])
            rows.append(
                {
                    "case": name,
                    "run": run,
                    "max_dw": np.max(np.abs(py.solution_w - r["solution_w"])),
                    "d_loss_v": abs(py.loss_v - r["loss_v"]),
                    "max_dgap": np.max(np.abs(py.gap - r["gap"])),
                }
            )
    return pd.DataFrame(rows)


def degeneracy(dp: DataPrep) -> pd.DataFrame:
    """Each predictor's size across the 16 units before and after Synth's scaling."""
    X = np.column_stack([dp.X0, dp.X1])
    X_scaled = np.column_stack(scale_predictors(dp.X0, dp.X1))
    flagged = degenerate_predictors(dp)
    return pd.DataFrame(
        {
            "predictor": dp.predictor_names,
            "max_abs": np.abs(X).max(axis=1),
            "sd": [math.sqrt(r_var(row)) for row in X],
            "max_abs_scaled": np.abs(X_scaled).max(axis=1),
            "degenerate": [name in flagged for name in dp.predictor_names],
        }
    )


def placebo_ranking(gaps: pd.DataFrame) -> pd.DataFrame:
    """By unit (columns of ``gaps``): pre-MSPE, post/pre RMSPE ratio, and the
    rank of the ratio (1 is the largest) with n, p = rank / n and the floor 1 / n."""
    pre_mspe = (gaps.loc[list(FIT_YEARS)] ** 2).mean()
    ratio = np.sqrt((gaps.loc[list(POST_YEARS)] ** 2).mean() / pre_mspe)
    rank = ratio.rank(ascending=False, method="max").astype(int)
    n = len(ratio)
    table = pd.DataFrame(
        {"pre_mspe": pre_mspe, "ratio": ratio, "rank": rank, "n": n, "p": rank / n}
    ).assign(p_floor=1 / n)
    return table.rename_axis("unit").sort_values("rank")


def loo_table(loo: dict[str, pd.Series], weights: pd.Series) -> pd.DataFrame:
    rows = [
        {
            "dropped": donor,
            "weight": weights[donor],
            "pre_mspe": (gap.loc[list(FIT_YEARS)] ** 2).mean(),
            **{f"gap_{year}": gap.loc[year] for year in POST_YEARS},
        }
        for donor, gap in loo.items()
    ]
    return pd.DataFrame(rows)


def fragility(records: dict, sensitivity: dict) -> pd.DataFrame:
    """loss_v and the 2023 gap of the published fit and of four variants."""

    def run(case, label="All"):
        r = records[case]["runs"][label]
        return r["loss_v"], r_gap(records[case], label).loc[GAP_YEAR]

    def sensitivity_run(label):
        r = sensitivity["runs"][label]
        return r["loss_v"], r["gap_2023"]

    variants = [
        ("published", 'Published fit: optimx "All"', run("thesis_main")),
        (
            "decimal_roundtrip",
            "Same R code, inputs round-tripped through decimal JSON (changes of about 1e-15)",
            sensitivity_run("decimal_roundtrip"),
        ),
        (
            "better_v",
            "synth(custom.v = V*): a lower loss than the published optimum",
            sensitivity_run("better_v"),
        ),
        (
            "default_optim",
            "Synth's default optimizer (Nelder-Mead, BFGS)",
            run("thesis_default_optim", "default"),
        ),
        (
            "window_2014",
            'Fit window 2014-2020, optimx "All"',
            run("thesis_window_2014"),
        ),
    ]
    return pd.DataFrame(
        [
            {"variant": v, "description": d, "loss_v": loss, "gap_2023": gap}
            for v, d, (loss, gap) in variants
        ]
    )


def main(results_dir: Path | None = None) -> None:
    offline.enforce()
    root = paths.RESULTS if results_dir is None else Path(results_dir)
    out = root / "thesis-as-published"
    out.mkdir(parents=True, exist_ok=True)

    cases = {n: c for n, c in specs.load().items() if n.startswith("thesis_")}
    records = {n: hexio.load(paths.R_RECORD / f"{n}.json") for n in cases}
    sensitivity = hexio.load(paths.R_RECORD / "sensitivity.json")
    frame = read_csv_like_r(paths.THESIS_CSV)
    datapreps = {n: case_dataprep(frame, c) for n, c in cases.items()}

    main_record, main_dp = records["thesis_main"], datapreps["thesis_main"]
    main_run = main_record["runs"]["All"]
    weights = pd.Series(main_run["solution_w"], index=main_record["control_names"])
    gaps = pd.DataFrame(
        {
            "treated": main_dp.Y1plot.ravel(),
            "synthetic": main_run["synthetic"],
            "gap": main_run["gap"],
        },
        index=pd.Index(main_record["plot_years"], name="year"),
    )

    main_controls = set(main_record["control_names"])
    loo = {}
    for name, record in records.items():
        if name.startswith("thesis_loo_"):
            (dropped,) = main_controls - set(record["control_names"])
            loo[dropped] = r_gap(record)
    loo = dict(sorted(loo.items(), key=lambda item: -weights[item[0]]))

    placebo_gaps = pd.DataFrame(
        {
            record["treated_name"]: r_gap(record)
            for name, record in records.items()
            if name == "thesis_main" or name.startswith("thesis_placebo_")
        }
    )
    ranking = placebo_ranking(placebo_gaps)

    tables = {
        "weights": weights.rename_axis("unit").rename("weight").reset_index(),
        "v_weights": pd.DataFrame(
            {"predictor": main_record["predictor_names"], "v": main_run["solution_v"]}
        ),
        "gaps": gaps.reset_index(),
        "loo": loo_table(loo, weights),
        "placebo": ranking.reset_index(),
        "verification": verification(records, datapreps),
        "degeneracy": degeneracy(main_dp),
        "fragility": fragility(records, sensitivity),
    }
    for name, table in tables.items():
        write_table(table, out, name, label=LABEL)

    post_start = POST_YEARS[0]
    with plots.style():
        figures = {
            "path_and_gap": plots.path_and_gap(gaps, post_start, label=LABEL),
            "placebos": plots.placebos(
                placebo_gaps,
                ranking,
                main_record["treated_name"],
                post_start,
                label=LABEL,
            ),
            "loo": plots.loo(r_gap(main_record), loo, post_start, label=LABEL),
            "donor_pools": plots.donor_pools(weights, CBDC_DONORS, label=LABEL),
        }
        for name, fig in figures.items():
            plots.save(fig, out, name)


if __name__ == "__main__":
    main()
