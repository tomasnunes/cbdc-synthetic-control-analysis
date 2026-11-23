# SPDX-License-Identifier: GPL-2.0-only
"""World Bank WDI client: one JSON response per indicator, 14 countries each."""

from __future__ import annotations

import json

import httpx

from cbdc_scm.data import RawFile, get

WDI_API = "https://api.worldbank.org/v2"
# Broad money growth, broad money / GDP, broad money / total reserves.
WDI_SERIES = ["FM.LBL.BMNY.ZG", "FM.LBL.BMNY.GD.ZS", "FM.LBL.BMNY.IR.ZS"]
# Absent from the WDI; listing them makes the whole request fail (error 120).
NOT_IN_WDI = ("MSR", "AIA")


def wdi_url(code: str, countries: list[str]) -> str:
    joined = ";".join(countries)
    return f"{WDI_API}/country/{joined}/indicator/{code}?format=json&per_page=2000"


def fetch_wdi(
    indicators: list[str], countries: list[str], *, client: httpx.Client | None = None
) -> list[RawFile]:
    """Fetch each indicator for ``countries`` minus MSR and AIA."""
    members = [c for c in countries if c not in NOT_IN_WDI]
    files = []
    for code in indicators:
        url = wdi_url(code, members)
        body = get(url, "application/json", client)
        meta, rows = _read_json(body, url)
        reported = rows[0]["indicator"]["id"]
        files.append(
            RawFile(f"wdi/{code}.json", url, reported, meta["lastupdated"], body)
        )
    return files


def _read_json(body: bytes, url: str) -> tuple[dict, list]:
    """``[metadata, rows]``. Errors come back as HTTP 200 with a one-item list."""
    try:
        meta, rows = json.loads(body)
    except ValueError:
        rows = None
    if not rows:
        raise ValueError(f"unexpected or empty response from {url}: {body[:200]!r}")
    return meta, rows
