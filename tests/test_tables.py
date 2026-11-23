# SPDX-License-Identifier: GPL-2.0-only
"""cbdc_scm.tables.write_table: a full-precision table and a 4-dp display table."""

from __future__ import annotations

import pandas as pd

from cbdc_scm.tables import write_table


def test_display_has_no_negative_zero(tmp_path):
    table = pd.DataFrame(
        {"unit": ["a", "b", "c", "d"], "gap": [-2.2e-15, -4e-5, -5e-5, -0.25]}
    )

    write_table(table, tmp_path, "t")

    display = pd.read_csv(tmp_path / "t_display.csv", dtype=str)
    full = pd.read_csv(tmp_path / "t.csv", dtype=str)
    # Values that round to zero print 0.0000, never -0.0000; -5e-5 rounds away.
    assert list(display["gap"]) == ["0.0000", "0.0000", "-0.0001", "-0.2500"]
    assert list(full["gap"]) == ["-2.2e-15", "-4e-05", "-5e-05", "-0.25"]
    assert list(display["unit"]) == list(full["unit"]) == ["a", "b", "c", "d"]
