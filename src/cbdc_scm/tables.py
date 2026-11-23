# SPDX-License-Identifier: GPL-2.0-only
"""Result tables, written the same way by every analysis.

Each table goes out twice: ``<name>.csv`` with floats at full precision (they
read back to the same doubles), which ``make check-results`` compares within a
tolerance, and ``<name>_display.csv`` rounded to 4 decimal places for reading,
whose numbers it compares within one display unit and whose text exactly. A
display value that rounds to zero prints ``0.0000``, never ``-0.0000``.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

DISPLAY_ZERO = 5e-5
"""A float smaller than this in absolute value prints as zero at 4 decimals."""


def write_table(
    table: pd.DataFrame, directory: Path, name: str, label: str | None = None
) -> None:
    """Write ``table`` (its index left out) as ``<name>.csv`` and
    ``<name>_display.csv`` in ``directory``, with a ``label`` column if given."""
    if label is not None:
        table = table.assign(label=label)
    table.to_csv(directory / f"{name}.csv", index=False)
    display = table.copy()
    floats = display.select_dtypes("float").columns
    display[floats] = display[floats].mask(display[floats].abs() < DISPLAY_ZERO, 0.0)
    display.to_csv(directory / f"{name}_display.csv", index=False, float_format="%.4f")
