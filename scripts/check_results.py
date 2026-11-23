#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Compare regenerated results with the committed ones.

Usage: check_results.py REGENERATED_DIR COMMITTED_DIR

Every file must be present on both sides, and each pair of tables must have
the same columns and the same number of rows. In a ``<name>.csv`` table, a
column that reads as numbers on both sides must agree within rtol 1e-9 and
atol 1e-12 (Accelerate on macOS and OpenBLAS on Linux differ in the last
bits). In a ``*_display.csv`` table, rounded to 4 decimal places, such a
column must agree within one display unit (1e-4, plus 1e-9 for the parsing):
last-bit noise can flip the last digit of a value near a rounding tie, or
print ``-0.0000`` for a zero. Any other column (labels, flags such as
``interpolation``) must match exactly. Figures must exist but are not
compared. Any other file must match byte for byte. The R record under
``thesis-as-published/r/`` is skipped: only ``make r-record`` writes it.
Dot-files are skipped too.

Exits 1 and prints ``file: problem`` lines, at most 10 per file.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RTOL = 1e-9
ATOL = 1e-12
DISPLAY_ATOL = 1e-4 + 1e-9  # one unit in the 4th decimal place
FIGURES = {".png", ".svg"}
R_RECORD = "thesis-as-published/r/"
MAX_PER_FILE = 10


def files(root: Path) -> set[str]:
    """Paths of the files under ``root``, relative to it, without the R record
    or dot-files (an untracked Finder ``.DS_Store``, say)."""
    paths = (p.relative_to(root) for p in root.rglob("*") if p.is_file())
    return {
        rel.as_posix()
        for rel in paths
        if not rel.as_posix().startswith(R_RECORD)
        and not any(part.startswith(".") for part in rel.parts)
    }


def numbers(column: pd.Series) -> np.ndarray | None:
    """The column as floats (empty cells are NaN), or None if a cell is not a number."""
    try:
        return column.replace("", "nan").to_numpy(dtype=float)
    except ValueError:
        return None


def compare_table(new: Path, old: Path, display: bool) -> list[str]:
    a = pd.read_csv(new, dtype=str, keep_default_na=False)
    b = pd.read_csv(old, dtype=str, keep_default_na=False)
    if list(a.columns) != list(b.columns):
        return [f"columns {list(a.columns)} vs {list(b.columns)}"]
    if len(a) != len(b):
        return [f"{len(a)} rows vs {len(b)}"]

    problems = []
    for column in a.columns:
        new_text, old_text = a[column], b[column]
        x, y = numbers(new_text), numbers(old_text)
        if x is None or y is None:
            differ = (new_text != old_text).to_numpy()
        elif display:
            differ = ~np.isclose(x, y, rtol=0, atol=DISPLAY_ATOL, equal_nan=True)
        else:
            differ = ~np.isclose(x, y, rtol=RTOL, atol=ATOL, equal_nan=True)
        problems += [
            f"row {i + 1}, column {column!r}: {new_text.iloc[i]} vs {old_text.iloc[i]}"
            for i in np.flatnonzero(differ)
        ]
    return problems


def compare(regenerated: Path, committed: Path) -> list[str]:
    """One ``file: problem`` line per difference."""
    new, old = files(regenerated), files(committed)
    problems = [f"{rel}: not in the committed results" for rel in sorted(new - old)]
    problems += [
        f"{rel}: missing from the regenerated results" for rel in sorted(old - new)
    ]
    for rel in sorted(new & old):
        a, b = regenerated / rel, committed / rel
        if a.suffix in FIGURES:
            continue
        if a.suffix == ".csv":
            found = compare_table(a, b, display=rel.endswith("_display.csv"))
        else:
            found = [] if a.read_bytes() == b.read_bytes() else ["contents differ"]
        if len(found) > MAX_PER_FILE:
            found = found[:MAX_PER_FILE] + [f"... and {len(found) - MAX_PER_FILE} more"]
        problems += [f"{rel}: {problem}" for problem in found]
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("regenerated", type=Path)
    parser.add_argument("committed", type=Path)
    args = parser.parse_args(argv)

    problems = compare(args.regenerated, args.committed)
    for problem in problems:
        print(problem)
    if problems:
        return 1
    checked = len(files(args.committed))
    print(f"no differences from {args.committed} ({checked} files checked)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
