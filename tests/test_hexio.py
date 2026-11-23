# SPDX-License-Identifier: GPL-2.0-only
"""Hex-float fixture format: Python round trip and R <-> Python agreement."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import array_shapes, arrays

from cbdc_scm.scm import hexio

R_HEXIO = Path(__file__).resolve().parents[1] / "reproduction" / "r" / "hexio.R"


def _r_has_jsonlite() -> bool:
    if shutil.which("Rscript") is None:
        return False
    probe = subprocess.run(
        ["Rscript", "-e", "library(jsonlite)"], check=False, capture_output=True
    )
    return probe.returncode == 0


needs_r = pytest.mark.skipif(
    not _r_has_jsonlite(), reason="Rscript with jsonlite not available"
)


def _same_bits(a: np.ndarray, b: np.ndarray) -> bool:
    """Bitwise equality, with every NaN treated as the same value."""
    if a.shape != b.shape:
        return False
    nan = np.isnan(a)
    if not np.array_equal(nan, np.isnan(b)):
        return False
    return a[~nan].tobytes() == b[~nan].tobytes()


@given(arrays(np.float64, array_shapes(min_dims=1, max_dims=3, min_side=0, max_side=4)))
def test_roundtrip_bitwise(a):
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "x.json"
        hexio.dump({"a": a}, path)
        loaded = hexio.load(path)["a"]
    assert isinstance(loaded, np.ndarray)
    assert _same_bits(loaded, a)


def test_arrays_are_stored_column_major(tmp_path):
    a = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    hexio.dump(a, tmp_path / "x.json")
    raw = json.loads((tmp_path / "x.json").read_text())
    assert raw["shape"] == [2, 3]
    assert [float.fromhex(s) for s in raw["__ndarray__"]] == [
        1.0,
        4.0,
        2.0,
        5.0,
        3.0,
        6.0,
    ]
    assert np.array_equal(hexio.load(tmp_path / "x.json"), a)


def test_scalars_are_hex_strings_on_disk(tmp_path):
    hexio.dump(
        {"x": 0.1, "nan": float("nan"), "inf": float("inf"), "ninf": -float("inf")},
        tmp_path / "x.json",
    )
    raw = json.loads((tmp_path / "x.json").read_text())
    assert raw == {
        "x": "0x1.999999999999ap-4",
        "nan": "nan",
        "inf": "inf",
        "ninf": "-inf",
    }


def test_na_is_null(tmp_path):
    path = tmp_path / "x.json"
    hexio.dump({"v": [1.5, None, "label"]}, path)
    assert json.loads(path.read_text())["v"] == [(1.5).hex(), None, "label"]
    assert hexio.load(path) == {"v": [1.5, None, "label"]}


def test_signed_zero_and_specials_roundtrip(tmp_path):
    path = tmp_path / "x.json"
    hexio.dump([-0.0, float("inf"), -float("inf"), float("nan")], path)
    out = hexio.load(path)
    assert str(out[0]) == "-0.0"
    assert out[1] == float("inf") and out[2] == -float("inf")
    assert out[3] != out[3]


@st.composite
def _trees(draw):
    leaf = st.one_of(
        st.floats(allow_nan=True, allow_infinity=True),
        st.none(),
        st.text(alphabet="abcxyz _-", min_size=1, max_size=6),
    )
    return draw(
        st.recursive(
            leaf,
            lambda c: st.one_of(
                st.lists(c, max_size=3),
                st.dictionaries(
                    st.text(alphabet="abc", min_size=1, max_size=3), c, max_size=3
                ),
            ),
            max_leaves=8,
        )
    )


def _equal(a, b):
    if isinstance(a, float):
        return isinstance(b, float) and (
            math.isnan(a) and math.isnan(b) or a.hex() == b.hex()
        )
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(map(_equal, a, b))
    if isinstance(a, dict):
        return (
            isinstance(b, dict)
            and a.keys() == b.keys()
            and all(_equal(a[k], b[k]) for k in a)
        )
    return a == b


@given(_trees())
def test_nested_roundtrip(tree):
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "x.json"
        hexio.dump(tree, path)
        assert _equal(tree, hexio.load(path))


def test_rejects_decimal_float_and_non_float_arrays(tmp_path):
    with pytest.raises(TypeError):
        hexio.dump(np.arange(3), tmp_path / "x.json")
    (tmp_path / "d.json").write_text('{"x": [0.1]}')
    with pytest.raises(TypeError):
        hexio.load(tmp_path / "d.json")


@needs_r
def test_reads_r_written_file(tmp_path):
    path = tmp_path / "r.json"
    code = (
        f'source("{R_HEXIO}"); '
        "m <- matrix(c(1.5, NA, 3, -0, 5, Inf), nrow = 2); "
        'hex_write_json(list(v = c(0.1, NA, Inf, -0), s = hex_scalar("tag"), m = m, n = c(NaN, -Inf)), '
        f'"{path}")'
    )
    subprocess.run(["Rscript", "-e", code], check=True, capture_output=True)
    out = hexio.load(path)

    v = out["v"]
    assert [x.hex() if x is not None else None for x in v] == [
        (0.1).hex(),
        None,
        "inf",
        (-0.0).hex(),
    ]
    assert out["s"] == "tag"
    n = out["n"]
    assert n[0] != n[0] and n[1] == -float("inf")
    m = out["m"]
    assert m.shape == (2, 3)
    expected = np.array([[1.5, 3.0, 5.0], [np.nan, -0.0, np.inf]])
    assert _same_bits(m, expected)  # NA arrives as NaN inside arrays; signed zero kept


def _r_roundtrip(tmp_path, expr):
    path = tmp_path / "t.json"
    code = f'source("{R_HEXIO}"); hex_write_json({expr}, "{path}")'
    subprocess.run(["Rscript", "-e", code], check=True, capture_output=True)
    return hexio.load(path)


@needs_r
def test_r_atomic_vector_is_array_at_every_length(tmp_path):
    out = _r_roundtrip(
        tmp_path,
        "list(one = c(1), two = c(0.25, 0.75), none = numeric(0), "
        "named1 = c(a = 2), named2 = c(BRB = 0.4, JAM = 0.6), chr1 = 'x')",
    )
    assert out["one"] == [1.0]
    assert out["two"] == [0.25, 0.75]
    assert out["none"] == []
    assert out["named1"] == [2.0]  # names are dropped, never an object
    assert out["named2"] == [0.4, 0.6]
    assert out["chr1"] == ["x"]


@needs_r
def test_r_scalars_are_explicit(tmp_path):
    out = _r_roundtrip(
        tmp_path,
        "list(a = hex_scalar(1), b = hex_scalar('tag'), c = hex_scalar(NA_real_), "
        "d = jsonlite::unbox(0.5), e = hex_scalar(c(k = 3L)))",
    )
    assert out["a"] == 1.0
    assert out["b"] == "tag"
    assert out["c"] is None
    assert out["d"] == 0.5
    assert out["e"] == 3
