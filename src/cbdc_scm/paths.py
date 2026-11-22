# SPDX-License-Identifier: GPL-2.0-only
"""Canonical repository locations.

``RESULTS`` honours ``CBDC_RESULTS_DIR`` and is resolved on every access, so a
test or ``make check-results`` can redirect outputs. The R record and the test
fixtures are committed inputs and are always read from the repository.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO: Path = Path(__file__).resolve().parents[2]
THESIS_CSV: Path = (
    REPO / "data" / "thesis-2024-05-15" / "synthetic-control-dataset-bahamas-yearly.csv"
)
FIXTURES: Path = REPO / "tests" / "fixtures"
R_RECORD: Path = REPO / "results" / "thesis-as-published" / "r"
THIRD_PARTY: Path = REPO / "data" / "third_party"


def __getattr__(name: str) -> Path:
    if name == "RESULTS":
        override = os.environ.get("CBDC_RESULTS_DIR")
        return Path(override) if override else REPO / "results"
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
