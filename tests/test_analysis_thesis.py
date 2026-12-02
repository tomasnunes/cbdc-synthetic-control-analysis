# SPDX-License-Identifier: GPL-2.0-only
"""Analyses 01 (the thesis as published) and 02 (the corrected estimate):
their tables, headline numbers and byte-stable figures, and the R record that
01 reads."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cbdc_scm import paths
from cbdc_scm.scm import hexio

LABEL = "As published (2024): numerically degenerate specification"
AS_PUBLISHED_TABLES = [
    "weights",
    "v_weights",
    "gaps",
    "loo",
    "placebo",
    "verification",
    "degeneracy",
    "fragility",
]
CORRECTED_TABLES = [
    "weights",
    "gaps",
    "placebo",
    "loo",
    "in_time",
    "window_2014",
    "donor_pools",
    "certificates",
]
FIGURES = ["path_and_gap", "placebos", "loo", "donor_pools"]


@pytest.fixture(scope="module")
def results(tmp_path_factory, run_offline):
    root = tmp_path_factory.mktemp("results")
    run_offline(["01_thesis_as_published", "02_thesis_corrected"], root)
    return root


def read(results, run: str, table: str) -> pd.DataFrame:
    return pd.read_csv(results / run / f"{table}.csv")


def test_thesis_scripts_run_offline(results):
    for run, tables in [
        ("thesis-as-published", AS_PUBLISHED_TABLES),
        ("thesis-corrected", CORRECTED_TABLES),
    ]:
        expected = {f"{t}.csv" for t in tables} | {f"{t}_display.csv" for t in tables}
        expected |= {f"{f}.{ext}" for f in FIGURES for ext in ("png", "svg")}
        written = {p.name for p in (results / run).iterdir()}
        assert expected <= written, sorted(expected - written)


def test_as_published_labelled(results):
    directory = results / "thesis-as-published"
    tables = sorted(directory.glob("*.csv"))
    assert len(tables) == 2 * len(AS_PUBLISHED_TABLES)
    for path in tables:
        table = pd.read_csv(path)
        assert (table["label"] == LABEL).all(), path.name
    for name in FIGURES:
        assert LABEL in (directory / f"{name}.svg").read_text(), name


def test_corrected_headline_numbers(results):
    gaps = read(results, "thesis-corrected", "gaps").set_index("year")
    assert gaps.loc[2023, "gap"] == pytest.approx(-1.0235, abs=5e-4)

    bahamas = read(results, "thesis-corrected", "placebo").set_index("unit").loc["BS"]
    assert (bahamas["rank"], bahamas["n"]) == (2, 16)
    assert bahamas["p"] == pytest.approx(0.125)
    assert bahamas["p_floor"] == pytest.approx(0.0625)


def test_window_2014_redemeaned(results):
    window = read(results, "thesis-corrected", "window_2014")
    assert len(window) == 1
    row = window.iloc[0]
    assert row["pre_mspe"] == pytest.approx(0.0063372, abs=1e-6)
    gaps = [row[f"gap_{year}"] for year in (2021, 2022, 2023)]
    assert gaps == pytest.approx([0.525, -0.770, -1.671], abs=1e-3)


def test_verification_all_pass(results):
    verification = read(results, "thesis-as-published", "verification")
    # main, default optimizer, 7 leave-one-out, 15 placebos, two 2014 windows
    assert len(verification) == 26
    assert (verification["max_dw"] <= 1e-12).all()


def test_fragility_table(results):
    fragility = read(results, "thesis-as-published", "fragility").set_index("variant")
    # variant: (loss_v, 2023 gap). The loss_v pins are R's loss_v (tests/fixtures/)
    # to 10 significant digits.
    expect = {
        "published": (0.01069564577, -1.082),
        "decimal_roundtrip": (0.01789600334, None),
        "better_v": (0.009707384425, -1.025),
        "default_optim": (0.02477216458, -0.043),
        "window_2014": (0.01118739286, -1.218),
    }
    assert list(fragility.index) == list(expect)
    for variant, (loss_v, gap_2023) in expect.items():
        assert fragility.loc[variant, "loss_v"] == pytest.approx(loss_v, rel=1e-6)
        if gap_2023 is not None:
            assert fragility.loc[variant, "gap_2023"] == pytest.approx(
                gap_2023, abs=1e-3
            )


def test_figures_byte_stable(results, tmp_path, run_offline):
    run_offline(["02_thesis_corrected"], tmp_path)

    first, second = results / "thesis-corrected", tmp_path / "thesis-corrected"
    figures = sorted(p.name for p in first.iterdir() if p.suffix in {".png", ".svg"})
    assert len(figures) == 2 * len(FIGURES)
    for name in figures:
        assert (first / name).read_bytes() == (second / name).read_bytes(), name


def test_figure_5_window_runs():
    """The two 2014-2020 window runs as docs/replication-notes.md quotes them
    against thesis Figure 5 (p. 21): only the re-demeaned run draws the
    figure's Bahamas series (+0.43 in 2014, 0.00 in 2017), and neither draws
    its gaps (about -0.32 in 2014 and +0.37 in 2021)."""

    def series(case: str) -> tuple[pd.Series, pd.Series]:
        record = hexio.load(paths.R_RECORD / f"{case}.json")
        run = record["runs"]["All"]
        gap = pd.Series(run["gap"], index=record["plot_years"])
        return gap + run["synthetic"], gap

    bahamas, gap = series("thesis_window_2014_redemeaned")
    assert bahamas.loc[[2014, 2017]].round(2).tolist() == [0.43, 0.0]
    assert gap.loc[[2014, 2021]].round(2).tolist() == [-0.14, -0.22]
    _, gap = series("thesis_window_2014")
    assert gap.loc[[2014, 2021]].round(2).tolist() == [-0.10, 0.72]


def test_r_record_equals_fixtures(load_fixture):
    # The record keeps a subset of each fixture's keys and run fields (not the
    # optimx tables); every value it keeps must equal the fixture's.
    records = sorted(paths.R_RECORD.glob("*.json"))
    assert len(records) == 27  # 26 thesis cases and the sensitivity runs
    for path in records:
        record, fixture = hexio.load(path), load_fixture(path.stem)
        for key, value in record.items():
            if key != "runs":
                np.testing.assert_equal(
                    value, fixture[key], err_msg=f"{path.stem} {key}"
                )
        for label, run in record["runs"].items():
            for field, value in run.items():
                expected = fixture["runs"][label][field]
                np.testing.assert_equal(
                    value, expected, err_msg=f"{path.stem} {label} {field}"
                )
