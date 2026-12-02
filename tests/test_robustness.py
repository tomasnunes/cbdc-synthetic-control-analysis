# SPDX-License-Identifier: GPL-2.0-only
"""Analysis 05: ADH with covariates in levels under the missing-data rules (R
nested-V runs from ``make r-robustness``, verified at R's V), cross-validation,
demeaning variants, windows and the theory illustration."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cbdc_scm import paths
from cbdc_scm.scm.outcome_only import fit_outcome_only
from cbdc_scm.scm.synth_r.synth import synth
from cbdc_scm.thesis import FIT_YEARS, POST_YEARS, TREATED, outcomes

Y = outcomes(pd.read_csv(paths.THESIS_CSV))  # Y_raw
TABLES = [
    "adh_levels",
    "cross_validation",
    "demeaning_variants",
    "windows",
    "launch_timing",
    "theory",
]

# An earlier 2026 run (unpinned system R library): (spec, optimizer) -> (MSPE,
# 2023 gap). The as-is run keeps the 0.0 placeholders and is labelled invalid.
PREVIEW = {
    ("rule_A", "All"): (0.02269, -0.153),
    ("rule_A", "default"): (0.0461, 0.337),
    ("rule_B", "All"): (0.04349, 0.258),
    ("rule_B", "default"): (0.06866, 0.309),
    ("as_is", "All"): (0.0444, 0.150),
    ("as_is", "default"): (0.0504, 0.334),
}
PLACEHOLDER_UNITS = ["MS", "AI", "DO"]
PLACEHOLDER_VARIABLES = ["FITB_PA", "BANK_PREM_RATE", "FM2_CH", "FM2_NGDP", "FM2_RES"]


@pytest.fixture(scope="module")
def results(tmp_path_factory, run_offline):
    root = tmp_path_factory.mktemp("results")
    run_offline(["05_robustness"], root)
    return root / "robustness"


def read(results, table: str) -> pd.DataFrame:
    return pd.read_csv(results / f"{table}.csv")


def matrices(case: dict) -> dict:
    return {name: case[name] for name in ("X1", "X0", "Z1", "Z0", "Y1plot", "Y0plot")}


def test_robustness_tables_written(results):
    expected = {f"{t}.csv" for t in TABLES} | {f"{t}_display.csv" for t in TABLES}
    assert expected <= {p.name for p in results.iterdir()}


def test_theory_illustration(results, load_fixture):
    fx = load_fixture("robustness_theory")
    run = fx["runs"]["All"]
    w_synth = pd.Series(run["solution_w"], index=fx["control_names"])
    oo = fit_outcome_only(Y, TREATED, list(w_synth.index), FIT_YEARS, POST_YEARS)
    rel = (run["loss_v"] - oo.pre_mspe) / oo.pre_mspe
    dw = float((w_synth - oo.w).abs().max())

    theory = read(results, "theory")
    assert len(theory) == 1
    row = theory.iloc[0]
    assert row["rel_mspe_gap"] == pytest.approx(rel, abs=1e-12)
    assert row["max_abs_dw"] == pytest.approx(dw, abs=1e-12)
    assert row["role"] == "test"  # rel about 7e-7, dw about 8e-7


@pytest.mark.parametrize(
    "rel, dw, role",
    [
        (9e-4, 9e-3, "test"),
        (1e-3, 1e-2, "test"),
        (1.1e-3, 9e-3, "illustration"),
        (9e-4, 1.1e-2, "illustration"),
        (1.1e-3, 1.1e-2, "illustration"),
    ],
)
def test_theory_role(rel, dw, role, load_analysis):
    robustness = load_analysis("05_robustness")

    assert robustness.theory_role(rel, dw) == role


def test_levels_rules_match_preview(results):
    adh = read(results, "adh_levels").set_index(["spec", "optimizer"])
    for key, (mspe, gap_2023) in PREVIEW.items():
        assert adh.loc[key, "estimator"] == "adh_levels"
        assert adh.loc[key, "pre_mspe"] == pytest.approx(mspe, abs=1e-4), key
        assert adh.loc[key, "gap_2023"] == pytest.approx(gap_2023, abs=1e-3), key
    invalid = adh.xs("as_is", level="spec")
    assert (invalid["note"] == "invalid: placeholders treated as data").all()


def test_levels_verified_at_r_v(load_fixture):
    fx = load_fixture("robustness_levels")
    assert len(fx["cases"]) == 6  # 3 specs x (full window, cross-validation)
    for name, case in fx["cases"].items():
        assert set(case["runs"]) == {"default", "All"}, name
        for label, run in case["runs"].items():
            r = synth(**matrices(case), custom_v=run["solution_v"])
            assert np.max(np.abs(r.solution_w - run["solution_w"])) <= 1e-12, (
                name,
                label,
            )


def test_levels_rules_have_no_zero_placeholders(load_fixture):
    fx = load_fixture("robustness_levels")
    for name, case in fx["cases"].items():
        cells = case["cells_2010"]  # the 2010 cells handed to dataprep
        values = [cells[u][v] for u in PLACEHOLDER_UNITS for v in PLACEHOLDER_VARIABLES]
        if name.startswith("as_is"):
            assert values.count(0.0) == 12, name  # the thesis CSV's placeholders
        else:
            assert 0.0 not in values, name


def test_same_pool_outcome_only_rows(results):
    adh = read(results, "adh_levels")
    weights = [c for c in adh.columns if c.startswith("w_")]
    for spec, n in [("rule_A", 12), ("rule_B", 13)]:
        rows = adh[adh["spec"] == spec].set_index("estimator")
        assert rows.loc["outcome_only", "donors"] == n
        pools = adh[adh["spec"] == spec][weights].notna()
        assert (pools == pools.iloc[0]).all().all(), spec  # one donor set per spec
        assert pools.iloc[0].sum() == n


def test_no_demeaning_variant(results):
    variants = read(results, "demeaning_variants").set_index("variant")
    assert set(variants.index) == {"fit", "none"}
    assert variants.loc["fit", "pre_mspe"] == pytest.approx(0.0078646514, rel=1e-8)
    assert variants.loc["none", "pre_mspe"] == pytest.approx(0.1402, abs=1e-4)
    assert variants.loc["none", "gap_2023"] == pytest.approx(0.006, abs=1e-3)
    assert variants.loc["none", ["demean_start", "demean_end"]].isna().all()


def test_no_full_sample_demeaning_in_results(results):
    for name in TABLES:
        assert {"demean_end", "fit_end"} <= set(read(results, name).columns), name
    tables = [*results.glob("*.csv"), *(paths.REPO / "results").rglob("*.csv")]
    for path in tables:
        table = pd.read_csv(path)
        if {"demean_end", "fit_end"} <= set(table.columns):
            demeaned = table.dropna(subset=["demean_end"])
            assert (demeaned["demean_end"] <= demeaned["fit_end"]).all(), path


def test_cross_validation_table_shape(results):
    cv = read(results, "cross_validation")
    assert {"train_mspe", "validation_mspe", "donors"} <= set(cv.columns)
    rows = {(r.estimator, r.donor_set, r.optimizer): r.donors for r in cv.itertuples()}
    assert rows == {
        ("outcome_only", "all15", "exact"): 15,
        ("outcome_only", "rule_A", "exact"): 12,
        ("outcome_only", "rule_B", "exact"): 13,
        ("adh_levels", "rule_A", "default"): 12,
        ("adh_levels", "rule_A", "All"): 12,
        ("adh_levels", "rule_B", "default"): 13,
        ("adh_levels", "rule_B", "All"): 13,
    }
    assert (cv[["fit_start", "fit_end"]].to_numpy() == [2010, 2015]).all()
    assert (cv[["demean_start", "demean_end"]].to_numpy() == [2010, 2015]).all()
