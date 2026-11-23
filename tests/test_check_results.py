# SPDX-License-Identifier: GPL-2.0-only
"""scripts/check_results.py: regenerated results against the committed ones
(numeric columns within rtol 1e-9 / atol 1e-12, everything else exactly)."""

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
]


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


def test_display_tables_exact(tmp_path):
    # "-0.0000" and "0.0000" are the same number, but a display table must
    # match as text.
    regenerated, committed = trees(tmp_path)
    rel = "thesis-corrected/gaps_display.csv"
    for root, cell in ((committed, "0.0000"), (regenerated, "-0.0000")):
        table = pd.read_csv(root / rel, dtype=str)
        table.loc[0, "gap"] = cell
        table.to_csv(root / rel, index=False)

    result = check(regenerated, committed)

    assert result.returncode == 1
    assert f"{rel}: row 1, column 'gap'" in result.stdout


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
