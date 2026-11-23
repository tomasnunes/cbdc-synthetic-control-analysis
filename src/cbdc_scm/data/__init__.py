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

# The treated unit (BHS) and the 15 donors, as ISO3 codes.
COUNTRIES: list[str] = [
    "BHS", "ATG", "BRB", "BLZ", "DMA", "GRD", "KNA", "VCT",
    "LCA", "MSR", "AIA", "TTO", "JAM", "FJI", "MUS", "DOM",
]  # fmt: skip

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
