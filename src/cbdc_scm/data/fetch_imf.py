# SPDX-License-Identifier: GPL-2.0-only
"""IMF SDMX 2.1 client: one SDMX-CSV file per country, flow and frequency.

Each request asks for one country and all of a flow's indicators joined with
``+``. A series with no data for that country (no policy rate in the ECCU, no
T-bill in MSR, AIA and DOM) is simply absent from the response, so no request
comes back empty. ``?detail=dataonly`` blanks the repeated metadata columns and
keeps ``TIME_PERIOD`` and ``OBS_VALUE``.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass

import httpx
import pandas as pd

from cbdc_scm.data import COUNTRIES, RawFile, get

IMF_DATA = "https://api.imf.org/external/sdmx/2.1/data"
IMF_ACCEPT = "application/vnd.sdmx.data+csv"
IMF_DETAIL = "dataonly"
REQUIRED = ["DATAFLOW", "COUNTRY", "FREQUENCY", "TIME_PERIOD", "OBS_VALUE"]
REPORTED_FLOW = re.compile(r"[^:]+:(?P<flow>[^(]+)\((?P<version>[^)]+)\)")


@dataclass(frozen=True)
class ImfSeries:
    version: str
    indicators: list[str]  # the key between COUNTRY and FREQUENCY
    freqs: list[str]
    countries: list[str]


IMF_SERIES: dict[str, ImfSeries] = {
    # Deposit, lending, savings, T-bill and policy rates. Monthly series give
    # the number of months behind each annual value.
    "MFS_IR": ImfSeries(
        version="9.0.0",
        indicators=[
            "MFS135_RT_PT_A_PT",
            "MFS162_RT_PT_A_PT",
            "MFS174_RT_PT_A_PT",
            "GSTBILY_RT_PT_A_PT",
            "MFS166_RT_PT_A_PT",
        ],
        freqs=["A", "M"],
        countries=COUNTRIES,
    ),
    # Headline index (INDEX_TYPE.COICOP_1999.TYPE_OF_TRANSFORMATION); inflation
    # is its annual percentage change. It equals the thesis inflation in 188 of
    # the 200 country-years where both exist (results/update/bridge.csv);
    # Belize 2011 and Barbados 2022 have no rebuilt value. SRP_IX ends KNA in
    # 2023.
    "CPI": ImfSeries(
        version="5.0.0",
        indicators=["CPI._T.IX"],
        freqs=["A"],
        countries=COUNTRIES,
    ),
    # Broad money in domestic currency (INDICATOR.UNIT), a level: growth is
    # computed from it. Only for MSR and AIA, which the WDI lacks.
    "MFS_MA": ImfSeries(
        version="10.0.1",
        indicators=["BM_MAI.XDC"],
        freqs=["A"],
        countries=["MSR", "AIA"],
    ),
}


def imf_url(
    flow: str, version: str, iso3: str, indicators: list[str], freq: str
) -> str:
    key = f"{iso3}.{'+'.join(indicators)}.{freq}"
    return f"{IMF_DATA}/IMF.STA,{flow},{version}/{key}?detail={IMF_DETAIL}"


def fetch_imf(
    flow: str,
    version: str,
    countries: list[str],
    indicators: list[str],
    freq: str,
    *,
    client: httpx.Client | None = None,
) -> list[RawFile]:
    """Fetch ``indicators`` at ``freq`` for each country, one file per country."""
    files = []
    for iso3 in countries:
        url = imf_url(flow, version, iso3, indicators, freq)
        body = get(url, IMF_ACCEPT, client)
        reported = _read_csv(body, url).DATAFLOW.iloc[0]
        match = REPORTED_FLOW.fullmatch(reported)
        if match is None:
            raise ValueError(f"unexpected DATAFLOW {reported!r} in response from {url}")
        path = f"imf/{flow}_{freq}_{iso3}.csv"
        files.append(RawFile(path, url, match["flow"], match["version"], body))
    return files


def parse_imf_csv(body: bytes, url: str) -> pd.DataFrame:
    """Tidy rows ``country, indicator, period, value`` from an SDMX-CSV response.

    ``indicator`` is the series key between COUNTRY and FREQUENCY, joined with
    dots as in the request (``MFS135_RT_PT_A_PT``, ``CPI._T.IX``). Periods stay
    strings (``2024``, ``2024-M01``). Empty observations are dropped.
    """
    table = _read_csv(body, url)
    columns = list(table.columns)
    key = columns[columns.index("COUNTRY") + 1 : columns.index("FREQUENCY")]
    rows = pd.DataFrame(
        {
            "country": table.COUNTRY,
            "indicator": table[key].agg(".".join, axis=1),
            "period": table.TIME_PERIOD,
            "value": table.OBS_VALUE.where(table.OBS_VALUE != "").astype(float),
        }
    )
    return rows.dropna(subset=["value"]).reset_index(drop=True)


def _read_csv(body: bytes, url: str) -> pd.DataFrame:
    """The response as strings; ``ValueError`` naming the URL unless usable."""
    try:
        table = pd.read_csv(io.BytesIO(body), dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError:
        raise ValueError(f"empty response from {url}") from None
    missing = [c for c in REQUIRED if c not in table.columns]
    if missing:
        raise ValueError(f"response from {url} lacks column(s) {', '.join(missing)}")
    if table.empty:
        raise ValueError(f"no rows in response from {url}")
    return table
