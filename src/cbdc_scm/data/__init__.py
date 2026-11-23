# SPDX-License-Identifier: GPL-2.0-only
"""Live data: IMF SDMX and World Bank fetchers, and the raw snapshot.

Only ``make fetch`` uses the network. Every fetch goes through :func:`get`,
which refuses when ``CBDC_OFFLINE=1``.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

import httpx

# The treated unit (BHS) and the 15 donors. ISO3: (2-letter code, as the
# thesis CSV labels the unit; country name).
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
COUNTRIES: list[str] = list(UNITS)  # as ISO3 codes

RETRIES = 3
BACKOFF_SECONDS = 1.0
TIMEOUT_SECONDS = 60.0


@dataclass(frozen=True)
class RawFile:
    """One untouched API response and where it goes in the snapshot."""

    path: str  # relative to the snapshot directory
    url: str
    flow: str  # as reported by the response
    version: str  # as reported by the response
    content: bytes


def get(url: str, accept: str, client: httpx.Client | None = None) -> bytes:
    """Return the body of ``url``, retrying transport errors, 429 and 5xx.

    Any other failure raises ``RuntimeError`` naming the URL.
    """
    if os.environ.get("CBDC_OFFLINE") == "1":
        raise RuntimeError(f"offline: not fetching {url} (CBDC_OFFLINE=1)")
    if client is None:
        with httpx.Client(timeout=TIMEOUT_SECONDS) as own:
            return get(url, accept, own)
    for attempt in range(RETRIES + 1):
        if attempt:
            time.sleep(BACKOFF_SECONDS * 2 ** (attempt - 1))
        try:
            response = client.get(url, headers={"Accept": accept})
        except httpx.TransportError as exc:
            problem = f"{type(exc).__name__}: {exc}"
            continue
        if response.is_success:
            return response.content
        problem = f"HTTP {response.status_code}"
        if response.status_code != 429 and response.status_code < 500:
            break
    raise RuntimeError(f"{problem} from {url}")
