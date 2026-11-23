# SPDX-License-Identifier: GPL-2.0-only
"""scripts/check_results.py: regenerated results against the committed ones
(numeric columns within rtol 1e-9 / atol 1e-12, display tables' numbers within
one display unit, everything else exactly)."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

from cbdc_scm import paths

SCRIPT = paths.REPO / "scripts" / "check_results.py"
COMMITTED = paths.REPO / "results"  # never CBDC_RESULTS_DIR
FILES = [
    "thesis-corrected/gaps.csv",
    "thesis-corrected/gaps_display.csv",
    "thesis-corrected/certificates.csv",
    "thesis-corrected/path_and_gap.svg",
    "thesis-as-published/placebo_display.csv",
]
DISPLAY = "thesis-corrected/gaps_display.csv"


def trees(tmp_path: Path) -> tuple[Path, Path]:
    """A few committed results files, and an identical 'regenerated' copy."""
    committed = tmp_path / "committed"
    for rel in FILES:
        (committed / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(COMMITTED / rel, committed / rel)
    regenerated = tmp_path / "regenerated"
    shutil.copytree(committed, regenerated)
    return regenerated, committed


def check(regenerated: Path, committed: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(regenerated), str(committed)],
        capture_output=True,
        text=True,
        check=False,
    )


def edit(path: Path, change) -> None:
    """Rewrite a CSV after ``change(table)``, as the analyses write it."""
    table = pd.read_csv(path)
    change(table)
    table.to_csv(path, index=False)


def set_cells(path: Path, **cells: str) -> None:
    """Set cells of the first row of a CSV, as text; nothing else changes."""
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    for column, cell in cells.items():
        table.loc[0, column] = cell
    table.to_csv(path, index=False)


def test_identical_trees_pass(tmp_path):
    result = check(*trees(tmp_path))

    assert result.returncode == 0, result.stdout


def test_tolerates_last_bit_noise(tmp_path):
    regenerated, committed = trees(tmp_path)

    def perturb(table: pd.DataFrame) -> None:
        for column in table.select_dtypes("float").columns:
            table[column] *= 1 + 5e-15

    edit(regenerated / "thesis-corrected/gaps.csv", perturb)
    edit(regenerated / "thesis-corrected/certificates.csv", perturb)
    # Proof that the noise reached the files: they now differ as text.
    assert (regenerated / "thesis-corrected/gaps.csv").read_text() != (
        committed / "thesis-corrected/gaps.csv"
    ).read_text()

    result = check(regenerated, committed)

    assert result.returncode == 0, result.stdout


def test_detects_real_change(tmp_path):
    regenerated, committed = trees(tmp_path)

    def nudge_2023(table: pd.DataFrame) -> None:
        table.loc[table["year"] == 2023, "gap"] += 1e-6

    edit(regenerated / "thesis-corrected/gaps.csv", nudge_2023)

    result = check(regenerated, committed)

    assert result.returncode == 1
    # 2023 is the 14th data row (2010 is row 1).
    assert "thesis-corrected/gaps.csv: row 14, column 'gap'" in result.stdout


def test_display_signed_zero_and_last_digit_tolerated(tmp_path):
    # Last-bit noise can print a zero as -0.0000 or flip a 4th decimal.
    regenerated, committed = trees(tmp_path)
    set_cells(committed / DISPLAY, gap="0.0000", treated="1.3637")
    set_cells(regenerated / DISPLAY, gap="-0.0000", treated="1.3638")

    result = check(regenerated, committed)

    assert result.returncode == 0, result.stdout


def test_display_two_unit_change_fails(tmp_path):
    regenerated, committed = trees(tmp_path)
    set_cells(committed / DISPLAY, treated="1.3637")
    set_cells(regenerated / DISPLAY, treated="1.3639")

    result = check(regenerated, committed)

    assert result.returncode == 1
    assert f"{DISPLAY}: row 1, column 'treated': 1.3639 vs 1.3637" in result.stdout


def test_display_text_cells_exact(tmp_path):
    regenerated, committed = trees(tmp_path)
    rel = "thesis-as-published/placebo_display.csv"
    set_cells(regenerated / rel, label="As published (2024)")

    result = check(regenerated, committed)

    assert result.returncode == 1
    assert f"{rel}: row 1, column 'label'" in result.stdout


def test_column_set_mismatch(tmp_path):
    regenerated, committed = trees(tmp_path)
    edit(regenerated / "thesis-corrected/gaps.csv", lambda t: t.pop("synthetic"))

    result = check(regenerated, committed)

    assert result.returncode == 1
    assert "thesis-corrected/gaps.csv: columns" in result.stdout


def test_row_count_mismatch(tmp_path):
    regenerated, committed = trees(tmp_path)
    lines = (committed / DISPLAY).read_text().splitlines(keepends=True)
    (regenerated / DISPLAY).write_text("".join(lines[:-1]))

    result = check(regenerated, committed)

    assert result.returncode == 1
    assert f"{DISPLAY}: {len(lines) - 2} rows vs {len(lines) - 1}" in result.stdout


def test_flags_compared_exactly(tmp_path):
    regenerated, committed = trees(tmp_path)

    def flip(table: pd.DataFrame) -> None:
        table.loc[0, "interpolation"] = True

    edit(regenerated / "thesis-corrected/certificates.csv", flip)

    result = check(regenerated, committed)

    assert result.returncode == 1
    assert "certificates.csv: row 1, column 'interpolation'" in result.stdout


def test_figures_exist_but_are_not_compared(tmp_path):
    regenerated, committed = trees(tmp_path)
    figure = "thesis-corrected/path_and_gap.svg"
    (regenerated / figure).write_text("<svg/>")
    assert check(regenerated, committed).returncode == 0

    (regenerated / figure).unlink()
    result = check(regenerated, committed)

    assert result.returncode == 1
    assert figure in result.stdout


def test_file_on_one_side_only_fails(tmp_path):
    regenerated, committed = trees(tmp_path)
    (regenerated / "thesis-corrected/extra.csv").write_text("x\n1\n")

    result = check(regenerated, committed)

    assert result.returncode == 1
    assert "thesis-corrected/extra.csv" in result.stdout


def test_untracked_dot_files_are_ignored(tmp_path):
    # Finder leaves a gitignored .DS_Store in folders it has shown.
    regenerated, committed = trees(tmp_path)
    (committed / ".DS_Store").write_bytes(b"\0")
    (committed / "thesis-corrected/.DS_Store").write_bytes(b"\0")

    result = check(regenerated, committed)

    assert result.returncode == 0, result.stdout


def test_r_record_is_not_expected_in_the_regenerated_tree(tmp_path):
    # results/thesis-as-published/r/ is written only by `make r-record`.
    regenerated, committed = trees(tmp_path)
    record = committed / "thesis-as-published/r/thesis_main.json"
    record.parent.mkdir(parents=True)
    shutil.copy(paths.R_RECORD / "thesis_main.json", record)

    result = check(regenerated, committed)

    assert result.returncode == 0, result.stdout
