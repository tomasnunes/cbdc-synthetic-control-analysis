# SPDX-License-Identifier: GPL-2.0-only
"""The panel rebuilt from the committed raw snapshot, and its bridge to the
frozen thesis CSV."""

from __future__ import annotations

import hashlib
import json

import pandas as pd
import pytest

from cbdc_scm import paths
from cbdc_scm.data.panel import bridge, build_panel, current_snapshot, outcome_matrix
from cbdc_scm.scm.outcome_only import fit_outcome_only

RATES = ["FIDR_PA", "FILR_PA", "FISR_PA", "FITB_PA"]
BRIDGE_YEARS = range(2010, 2023)
PLACEHOLDER = "placeholder_0_in_thesis"
PLACEHOLDERS = {
    *(
        (code, 2010, variable)
        for code in ("MS", "AI")
        for variable in ("FITB_PA", "BANK_PREM_RATE", "FM2_CH", "FM2_NGDP", "FM2_RES")
    ),
    ("DO", 2010, "FITB_PA"),
    ("DO", 2010, "BANK_PREM_RATE"),
}


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    return build_panel(current_snapshot())


@pytest.fixture(scope="module")
def bridged(panel) -> pd.DataFrame:
    return bridge(panel, paths.THESIS_CSV)


def flagged(table: pd.DataFrame, flag: str) -> pd.Series:
    return table["flag"].str.split(";").apply(lambda flags: flag in flags)


def cell(panel: pd.DataFrame, iso3: str, year: int, variable: str) -> pd.Series:
    return panel.set_index(["iso3", "year", "variable"]).loc[(iso3, year, variable)]


def test_snapshot_matches_manifest():
    snapshot = current_snapshot()
    manifest = json.loads((snapshot / "manifest.json").read_text())
    on_disk = {
        p.relative_to(snapshot).as_posix()
        for p in snapshot.rglob("*")
        if p.is_file()
        and not any(part.startswith(".") for part in p.relative_to(snapshot).parts)
    }
    assert on_disk - {"manifest.json"} == {e["path"] for e in manifest["files"]}
    for entry in manifest["files"]:
        body = (snapshot / entry["path"]).read_bytes()
        assert hashlib.sha256(body).hexdigest() == entry["sha256"], entry["path"]


def test_rates_bridge_2010_2022(bridged):
    years = bridged[bridged["year"].isin(BRIDGE_YEARS)]
    for variable in RATES:
        rows = years[(years["variable"] == variable) & ~flagged(years, PLACEHOLDER)]
        both = rows.dropna(subset=["thesis", "rebuilt"])
        assert both["diff"].abs().max() <= 5e-14, variable
    deposit = years[years["variable"] == "FIDR_PA"].dropna(subset=["thesis", "rebuilt"])
    assert len(deposit) == 16 * 13


def test_placeholders_flagged(bridged):
    rows = bridged[flagged(bridged, PLACEHOLDER)]
    assert set(zip(rows["code"], rows["year"], rows["variable"])) == PLACEHOLDERS
    assert (rows["thesis"] == 0).all()
    # FM2_CH for MS and AI 2010 is rebuilt from the MFS_MA broad money levels.
    rebuilt = rows.set_index(["code", "variable"])["rebuilt"]
    assert rebuilt.loc[("MS", "FM2_CH")] == pytest.approx(0.916788, abs=5e-7)
    assert rebuilt.loc[("AI", "FM2_CH")] == pytest.approx(-1.973310, abs=5e-7)
    assert rebuilt.drop([("MS", "FM2_CH"), ("AI", "FM2_CH")]).isna().all()


def test_partial_year_flagged(panel, bridged):
    for year, n in {2025: 2, 2024: 11, 2022: 3}.items():
        row = cell(panel, "TTO", year, "FIDR_PA")
        assert row["n_months"] == n, year
        assert row["partial_year"], year
    row = bridged.set_index(["code", "year", "variable"]).loc[("TT", 2022, "FIDR_PA")]
    assert "partial_year" in row["flag"].split(";")


def test_annual_only_years_not_flagged(panel):
    # Annual-only sources: MFS_MA broad money for MSR, and the CPI.
    for iso3, variable, value in [
        ("MSR", "FM2_CH", 1.3104),
        ("TTO", "PCPI_IX_CH", 4.6612),
    ]:
        row = cell(panel, iso3, 2015, variable)
        assert row["value"] == pytest.approx(value, abs=5e-5), iso3
        assert pd.isna(row["n_months"]), iso3
        assert not row["partial_year"], iso3


def test_annual_equals_monthly_mean(panel):
    # TT 2022: the annual deposit rate averages its 3 months; the annual
    # spread is not the mean of the monthly spreads.
    assert cell(panel, "TTO", 2022, "FIDR_PA")["annual_equals_monthly_mean"]
    assert not cell(panel, "TTO", 2022, "IR_SPREAD")["annual_equals_monthly_mean"]
    for iso3, variable in [("MSR", "FM2_CH"), ("TTO", "PCPI_IX_CH")]:
        assert pd.isna(cell(panel, iso3, 2015, variable)["annual_equals_monthly_mean"])


def test_build_panel_main_reproduces_committed(tmp_path, run_offline):
    run_offline(["03_build_panel"], tmp_path)

    for written, committed in [
        ("processed/panel.csv", paths.REPO / "data" / "processed" / "panel.csv"),
        ("update/bridge.csv", paths.REPO / "results" / "update" / "bridge.csv"),
    ]:
        assert (tmp_path / written).read_bytes() == committed.read_bytes(), written


def test_fm2_ngdp_flagged(bridged):
    rows = bridged[bridged["variable"] == "FM2_NGDP"]
    assert flagged(rows, "not_reproducible_FM2_NGDP").sum() > len(rows) / 2


def test_live_demeaned_reproduces_lead_weights(panel):
    Y = outcome_matrix(panel)
    donors = [unit for unit in Y.columns if unit != "BS"]
    # Weights use 2010-2020 only; the post years stop where BB's data ends (2022).
    fit = fit_outcome_only(Y, "BS", donors, range(2010, 2021), range(2021, 2023))
    corrected_weights = pd.read_csv(
        paths.REPO / "results" / "thesis-corrected" / "weights.csv"
    )
    expected = corrected_weights.set_index("unit")["weight"]
    assert set(donors) == set(expected.index)
    pd.testing.assert_series_equal(
        fit.w.round(4), expected.loc[donors].round(4), check_names=False
    )
