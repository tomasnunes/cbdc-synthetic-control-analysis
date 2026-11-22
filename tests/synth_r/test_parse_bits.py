# SPDX-License-Identifier: GPL-2.0-only
"""``read_csv_like_r`` gives R's ``read.csv`` double for every numeric cell."""

from __future__ import annotations

import math

import numpy as np
import pytest

from cbdc_scm import paths
from cbdc_scm.scm import hexio
from cbdc_scm.scm.synth_r.rnum import read_csv_like_r

DATASETS = {
    "thesis": paths.THESIS_CSV,
    "basque": paths.THIRD_PARTY / "basque" / "data.csv",
    "prop99": paths.THIRD_PARTY / "prop99" / "data.csv",
    "germany": paths.THIRD_PARTY / "germany" / "data.csv",
}
DTYPES = {"integer": np.dtype(np.int64), "double": np.dtype(np.float64)}


@pytest.mark.parametrize("ds", list(DATASETS))
def test_parse_bit_identical(ds):
    fixture = hexio.load(paths.FIXTURES / f"parsed_{ds}.json")
    assert paths.REPO / fixture["data"] == DATASETS[ds]
    columns = fixture["runs"]["read.csv"]["columns"]

    frame = read_csv_like_r(DATASETS[ds])

    assert len(frame) == fixture["nrow"]
    numeric = [name for name in frame.columns if frame[name].dtype.kind in "if"]
    assert numeric == list(columns)
    for name, column in columns.items():
        assert frame[name].dtype == DTYPES[column["type"]], name
        cells = zip(frame[name].tolist(), column["values"], strict=True)
        for row, (got, want) in enumerate(cells):
            if want is None:  # R's NA
                assert math.isnan(got), (name, row)
            elif column["type"] == "integer":
                assert got == want, (name, row)
            else:
                assert float(got).hex() == want.hex(), (name, row)
