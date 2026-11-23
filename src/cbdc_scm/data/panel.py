# SPDX-License-Identifier: GPL-2.0-only
"""The thesis panel rebuilt from a raw snapshot, and its bridge to the thesis CSV.

:func:`build_panel` recreates the thesis variables with the thesis formulas,
in long format over 2010-2025. Annual values come from the annual series.
``n_months`` counts the monthly observations of the same series in that year,
and is NA when there are none (a series reported annually only). A spread's
monthly series is the difference of its two rates in the months where both
are reported. Missing values are NA, never 0.

:func:`bridge` compares the rebuilt panel with the frozen thesis CSV.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pandas as pd

from cbdc_scm.data import COUNTRIES
from cbdc_scm.data.fetch_imf import parse_imf_csv
from cbdc_scm.data.snapshot import RAW

YEARS = range(2010, 2026)
# ISO3: (2-letter code, as the thesis CSV labels the unit; country name).
UNITS: dict[str, tuple[str, str]] = {
    "BHS": ("BS", "Bahamas"),
    "ATG": ("AG", "Antigua and Barbuda"),
    "BRB": ("BB", "Barbados"),
    "BLZ": ("BZ", "Belize"),
    "DMA": ("DM", "Dominica"),
    "GRD": ("GD", "Grenada"),
    "KNA": ("KN", "Saint Kitts and Nevis"),
    "VCT": ("VC", "Saint Vincent and the Grenadines"),
    "LCA": ("LC", "Saint Lucia"),
    "MSR": ("MS", "Montserrat"),
    "AIA": ("AI", "Anguilla"),
    "TTO": ("TT", "Trinidad and Tobago"),
    "JAM": ("JM", "Jamaica"),
    "FJI": ("FJ", "Fiji"),
    "MUS": ("MU", "Mauritius"),
    "DOM": ("DO", "Dominican Republic"),
}
RATES = {  # thesis variable: IMF MFS_IR indicator
    "FIDR_PA": "MFS135_RT_PT_A_PT",  # deposit rate
    "FILR_PA": "MFS162_RT_PT_A_PT",  # lending rate
    "FISR_PA": "MFS174_RT_PT_A_PT",  # savings rate
    "FITB_PA": "GSTBILY_RT_PT_A_PT",  # Treasury bill rate
    "FPOLM_PA": "MFS166_RT_PT_A_PT",  # policy rate
}
SPREADS = {  # thesis variable: (rate, minus rate)
    "IR_SPREAD": ("FILR_PA", "FIDR_PA"),
    "BANK_PREM_RATE": ("FILR_PA", "FITB_PA"),
}
WDI = {  # thesis variable: World Bank indicator
    "FM2_CH": "FM.LBL.BMNY.ZG",
    "FM2_NGDP": "FM.LBL.BMNY.GD.ZS",
    "FM2_RES": "FM.LBL.BMNY.IR.ZS",
}
CPI_INDEX = "CPI._T.IX"  # inflation is its annual percentage change
BROAD_MONEY = "BM_MAI.XDC"  # MSR and AIA only, which the WDI lacks
VARIABLES = [*RATES, *SPREADS, "PCPI_IX_CH", *WDI]

MEAN_TOL = 1e-6
"""An annual value within this of its months' mean equals it."""
DIFF_TOL = 1e-6
"""A rebuilt value more than this from the thesis value differs from it."""


def current_snapshot(raw: Path = RAW) -> Path:
    """The snapshot directory named by ``<raw>/CURRENT``."""
    return raw / (raw / "CURRENT").read_text().strip()


def read_snapshot(snapshot_dir: Path) -> pd.DataFrame:
    """Every observation in the snapshot as ``country, indicator, period, value``.

    ``country`` is the ISO3 code; periods are strings (``2024``, ``2024-M01``).
    """
    manifest = json.loads((snapshot_dir / "manifest.json").read_text())
    frames = []
    for entry in manifest["files"]:
        body = (snapshot_dir / entry["path"]).read_bytes()
        if manifest["gzip"]:
            body = gzip.decompress(body)
        if entry["path"].startswith("wdi/"):
            frames.append(_read_wdi(body))
        else:
            frames.append(parse_imf_csv(body, entry["url"]))
    return pd.concat(frames, ignore_index=True)


def build_panel(snapshot_dir: Path) -> pd.DataFrame:
    """The thesis variables for the 16 units over 2010-2025, one row per unit,
    year and variable, with columns:

    - ``iso3``, ``code`` (the thesis CSV's 2-letter label), ``country``,
      ``year``, ``variable``, ``value``;
    - ``n_months``: the monthly observations of the series in that year, NA
      when there are none;
    - ``annual_equals_monthly_mean``: whether ``value`` equals the mean of
      those months to ``MEAN_TOL``, NA unless both are present;
    - ``partial_year``: ``0 < n_months < 12``, i.e. fewer than 12 monthly
      observations are available. Whether the annual value is itself a
      partial average is what ``annual_equals_monthly_mean`` shows.
    """
    raw = read_snapshot(snapshot_dir)
    is_monthly = raw["period"].str.contains("-M")

    months = raw[is_monthly].assign(year=lambda d: d["period"].str[:4].astype(int))
    months = months.pivot(
        index=["country", "year", "period"], columns="indicator", values="value"
    )
    by_year = _rates(months).groupby(level=["country", "year"])
    n_months, month_mean = by_year.count(), by_year.mean()

    sources = raw[~is_monthly].assign(year=lambda d: d["period"].astype(int))
    sources = sources.pivot(
        index=["country", "year"], columns="indicator", values="value"
    )
    annual = _rates(sources)
    annual["PCPI_IX_CH"] = _growth(sources[CPI_INDEX])
    for variable, indicator in WDI.items():
        annual[variable] = sources[indicator]
    annual["FM2_CH"] = annual["FM2_CH"].combine_first(_growth(sources[BROAD_MONEY]))

    grid = pd.MultiIndex.from_product([COUNTRIES, YEARS], names=["iso3", "year"])

    def long(wide: pd.DataFrame) -> pd.Series:
        wide = wide.reindex(index=grid, columns=VARIABLES)
        return wide.rename_axis(columns="variable").stack()

    value, n, mean = long(annual), long(n_months.where(n_months > 0)), long(month_mean)
    equal = ((value - mean).abs() <= MEAN_TOL).astype("boolean")
    panel = pd.DataFrame(
        {
            "value": value,
            "n_months": n.astype("Int64"),
            "annual_equals_monthly_mean": equal.where(value.notna() & mean.notna()),
            "partial_year": (n > 0) & (n < 12),
        }
    ).reset_index()
    panel.insert(1, "code", panel["iso3"].map(lambda iso3: UNITS[iso3][0]))
    panel.insert(2, "country", panel["iso3"].map(lambda iso3: UNITS[iso3][1]))
    return panel


def outcome_matrix(
    panel: pd.DataFrame, variable: str = "FIDR_PA", values: str = "value"
) -> pd.DataFrame:
    """The ``values`` column of ``variable`` (its value, or e.g. ``n_months``)
    as years x 2-letter codes (the thesis CSV's country labels)."""
    rows = panel[panel["variable"] == variable]
    return rows.pivot(index="year", columns="code", values=values)


def bridge(panel: pd.DataFrame, thesis_csv: Path) -> pd.DataFrame:
    """The thesis value next to the rebuilt one, for every variable, unit and
    thesis year where either is present.

    ``diff`` is rebuilt minus thesis. ``flag`` joins with ``;`` whichever apply:

    - ``placeholder_0_in_thesis``: the thesis stores 0.0 for a missing value;
    - ``revised_2023``: a 2023 value that differs by more than ``DIFF_TOL``;
    - ``not_reproducible_FM2_NGDP``: an FM2_NGDP value that differs likewise;
    - ``partial_year``: the rebuilt value has fewer than 12 monthly observations.
    """
    thesis = pd.read_csv(thesis_csv).melt(
        id_vars=["country", "year"],
        value_vars=VARIABLES,
        var_name="variable",
        value_name="thesis",
    )
    rebuilt = panel[["variable", "code", "year", "value", "partial_year"]]
    table = thesis.rename(columns={"country": "code"}).merge(
        rebuilt.rename(columns={"value": "rebuilt"}), on=["variable", "code", "year"]
    )
    table = table.dropna(subset=["thesis", "rebuilt"], how="all").reset_index(drop=True)
    table["diff"] = table["rebuilt"] - table["thesis"]

    differs = table["diff"].abs() > DIFF_TOL
    flags = pd.DataFrame(
        {
            "placeholder_0_in_thesis": table["thesis"] == 0,
            "revised_2023": differs & (table["year"] == 2023),
            "not_reproducible_FM2_NGDP": differs & (table["variable"] == "FM2_NGDP"),
            "partial_year": table["partial_year"],
        }
    )
    table["flag"] = flags.apply(lambda row: ";".join(row.index[row]), axis=1)
    return table[["variable", "code", "year", "thesis", "rebuilt", "diff", "flag"]]


def _rates(series: pd.DataFrame) -> pd.DataFrame:
    """The five rates and the two spreads, from columns of MFS_IR indicators."""
    rates = series[list(RATES.values())].set_axis(list(RATES), axis=1)
    for spread, (rate, minus) in SPREADS.items():
        rates[spread] = rates[rate] - rates[minus]
    return rates


def _growth(level: pd.Series) -> pd.Series:
    """Percentage change on the previous year, by country; NA unless both
    years are present."""
    country, year = level.index.get_level_values(0), level.index.get_level_values(1)
    previous = pd.Series(
        level.to_numpy(), index=pd.MultiIndex.from_arrays([country, year + 1])
    )
    return 100 * (level / previous.reindex(level.index) - 1)


def _read_wdi(body: bytes) -> pd.DataFrame:
    """A WDI JSON response as ``country, indicator, period, value``."""
    _, rows = json.loads(body)
    return pd.DataFrame(
        [
            (r["countryiso3code"], r["indicator"]["id"], r["date"], r["value"])
            for r in rows
            if r["value"] is not None
        ],
        columns=["country", "indicator", "period", "value"],
    )
