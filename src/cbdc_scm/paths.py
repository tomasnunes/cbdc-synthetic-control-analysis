# SPDX-License-Identifier: GPL-2.0-only
"""Canonical repository locations.

``RESULTS`` and ``PANEL`` honour ``CBDC_RESULTS_DIR`` and are resolved on
every access, so a test or ``make check-results`` can redirect outputs; an
analysis given a results directory finds the panel with :func:`panel_csv`.
Read them as ``paths.RESULTS`` and ``paths.PANEL``, never from-import them: a
from-import freezes the value.
The R record and the test fixtures are committed inputs and are always read
from the repository.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # resolved by __getattr__ below
    RESULTS: Path
    PANEL: Path

REPO: Path = Path(__file__).resolve().parents[2]
THESIS_CSV: Path = (
    REPO / "data" / "thesis-2024-05-15" / "synthetic-control-dataset-bahamas-yearly.csv"
)
FIXTURES: Path = REPO / "tests" / "fixtures"
R_RECORD: Path = REPO / "results" / "thesis-as-published" / "r"
THIRD_PARTY: Path = REPO / "data" / "third_party"


def panel_csv(results_dir: Path | None = None) -> Path:
    """The rebuilt panel that analysis 03 writes and 04 reads:
    ``<results_dir>/processed/panel.csv`` for an analysis given
    ``results_dir``, else ``PANEL``."""
    if results_dir is None:
        override = os.environ.get("CBDC_RESULTS_DIR")
        results_dir = override if override else REPO / "data"
    return Path(results_dir) / "processed" / "panel.csv"


def __getattr__(name: str) -> Path:
    if name == "RESULTS":
        override = os.environ.get("CBDC_RESULTS_DIR")
        return Path(override) if override else REPO / "results"
    if name == "PANEL":
        return panel_csv()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
