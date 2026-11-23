# SPDX-License-Identifier: GPL-2.0-only
"""Analysis 04: the fixed-weight update to 2024, the 2025 refit sensitivity
and balanced-pool inference, on the panel that analysis 03 rebuilds."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cbdc_scm import paths

TABLES = [
    "weights",
    "gaps",
    "refit_2025",
    "placebo_2024",
    "placebo_2025",
    "loo",
    "in_time",
]
FIGURES = ["path_and_gap", "placebos_2024", "loo"]


@pytest.fixture(scope="module")
def results(tmp_path_factory, run_offline):
    root = tmp_path_factory.mktemp("results")
    run_offline(["03_build_panel", "04_update"], root)
    return root / "update"


def read(results, table: str) -> pd.DataFrame:
    return pd.read_csv(results / f"{table}.csv")


def test_fixed_weight_2024_gap(results):
    gaps = read(results, "gaps").set_index("year")
    assert gaps.loc[2024, "gap"] == pytest.approx(-1.191, abs=5e-3)
    # TT carries weight, and its 2022 and 2024 values average 3 and 11 months.
    assert gaps["n_months"].to_dict() == {2021: 12, 2022: 3, 2023: 12, 2024: 11}
    assert gaps.loc[2024, "partial"] == "TT 2024 (11 months)"


def test_2025_refit_sensitivity(results):
    refit = read(results, "refit_2025").set_index(["variant", "year"])
    assert refit["label"].str.contains("refit sensitivity").all()
    every, without_tt = refit.loc[("all_donors", 2025)], refit.loc[("without_TT", 2025)]
    assert every["donors"] == 12
    assert every["gap"] == pytest.approx(-0.649, abs=5e-3)
    assert every["n_months"] == 2  # TT 2025: January and February only
    assert without_tt["donors"] == 11
    assert without_tt["gap"] == pytest.approx(-0.455, abs=5e-3)
    assert without_tt["n_months"] == 12

    weights = read(results, "weights").set_index("unit")
    assert weights["refit_2025"].notna().sum() == 12
    assert weights.loc["TT", "refit_2025"] == pytest.approx(0.388, abs=5e-3)


def test_balanced_pool_inference(results):
    for table, n, dropped in [
        ("placebo_2024", 15, "BB"),
        ("placebo_2025", 13, "BB DO FJ"),
    ]:
        rows = read(results, table).set_index("sample")
        frozen, rebuilt = rows.loc["frozen_thesis"], rows.loc["rebuilt_balanced"]
        assert (frozen["n"], frozen["p"]) == (16, pytest.approx(0.125))
        assert (rebuilt["n"], rebuilt["dropped"]) == (n, dropped)
        assert rows["p_floor"].to_numpy() == pytest.approx(1 / rows["n"].to_numpy())
        assert (rows["pool_effect_note"].str.len() > 0).all()
        assert rows["excluded"].isna().all()  # no placebo interpolates

    # On the frozen data, dropping BB alone moves the Bahamas to the floor.
    same_units = read(results, "placebo_2024").set_index("sample")
    assert tuple(same_units.loc["frozen_balanced_units", ["rank", "n"]]) == (1, 15)


def test_fixed_weights_equal_thesis_pool(results):
    # BB, the one thesis donor without data through 2024, has weight 0 in the
    # thesis pool's fit, so dropping it leaves the other weights as they were.
    fixed = read(results, "weights").set_index("unit")["fixed_to_2024"]
    thesis = pd.read_csv(paths.REPO / "results" / "thesis-corrected" / "weights.csv")
    thesis = thesis.set_index("unit")["weight"]
    assert thesis["BB"] == 0
    assert set(fixed.index) == set(thesis.index) - {"BB"}
    # check-results' tolerances: the rebuilt deposit rates differ from the
    # thesis CSV's in the last bits.
    np.testing.assert_allclose(
        fixed, thesis.loc[fixed.index], rtol=1e-9, atol=1e-12, err_msg="weights"
    )


def test_no_2025_fixed_weight_gap(results):
    assert 2025 not in set(read(results, "gaps")["year"])
    # DO and FJ carry fixed weight (about .116) but have no 2025 value.
    weights = read(results, "weights").set_index("unit")
    assert weights.loc[["DO", "FJ"], "fixed_to_2024"].sum() == pytest.approx(
        0.116, abs=5e-4
    )
    assert weights.loc[["DO", "FJ"], "refit_2025"].isna().all()


def test_outputs_written_without_significant_wording(results):
    expected = {f"{t}.csv" for t in TABLES} | {f"{t}_display.csv" for t in TABLES}
    expected |= {f"{f}.{ext}" for f in FIGURES for ext in ("png", "svg")}
    written = {p.name for p in results.iterdir()}
    assert expected <= written, sorted(expected - written)
    for path in [*results.glob("*.csv"), *results.glob("*.svg")]:
        assert "significan" not in path.read_text().lower(), path.name
