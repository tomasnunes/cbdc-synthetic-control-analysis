# SPDX-License-Identifier: GPL-2.0-only
"""Hex-float JSON fixture format shared by R and Python.

Floats are stored as hex strings (Python ``float.hex``, R ``sprintf("%a")``)
so that a round trip is exact, including signed zero. The mapping:

* float -> hex string, e.g. ``"0x1.999999999999ap-4"``;
* NA / ``None`` -> JSON ``null``;
* NaN, +Inf, -Inf -> ``"nan"``, ``"inf"``, ``"-inf"``;
* numpy float64 array -> ``{"__ndarray__": [...], "shape": [...]}``, flattened
  in column-major (Fortran, R) order;
* dicts, lists, strings, ints and bools pass through.

A string that looks like a hex float or one of the special tokens is read back
as a float, so ``dump`` refuses such strings. Inside an ndarray ``null`` is read
back as NaN, since a float array has no other missing value.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

_HEX = re.compile(r"[+-]?0[xX][0-9a-fA-F]+(\.[0-9a-fA-F]*)?[pP][+-]?\d+")
_SPECIAL = {"nan": math.nan, "inf": math.inf, "-inf": -math.inf}


def _float_to_str(x: float) -> str:
    if math.isnan(x):
        return "nan"
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    return float(x).hex()


def _str_to_float(s: str) -> float:
    if s in _SPECIAL:
        return _SPECIAL[s]
    return float.fromhex(s)


def _is_float_string(s: str) -> bool:
    return s in _SPECIAL or _HEX.fullmatch(s) is not None


def _encode(obj: Any) -> Any:
    if obj is None:
        return None
    if isinstance(obj, (bool, int)):
        return obj
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return _float_to_str(float(obj))
    if isinstance(obj, str):
        if _is_float_string(obj):
            raise ValueError(f"string {obj!r} would be read back as a float")
        return obj
    if isinstance(obj, np.ndarray):
        if obj.dtype != np.float64:
            raise TypeError(f"only float64 arrays are supported, got {obj.dtype}")
        return {
            "__ndarray__": [_float_to_str(x) for x in obj.ravel(order="F")],
            "shape": list(obj.shape),
        }
    if isinstance(obj, dict):
        return {str(k): _encode(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_encode(v) for v in obj]
    raise TypeError(f"cannot encode {type(obj).__name__}")


def _decode(obj: Any) -> Any:
    if isinstance(obj, float):
        raise TypeError(f"decimal float {obj!r} in a hex-float fixture")
    if isinstance(obj, str):
        return _str_to_float(obj) if _is_float_string(obj) else obj
    if isinstance(obj, list):
        return [_decode(v) for v in obj]
    if isinstance(obj, dict):
        if "__ndarray__" in obj:
            flat = [
                math.nan if v is None else _str_to_float(v) for v in obj["__ndarray__"]
            ]
            return np.array(flat, dtype=np.float64).reshape(obj["shape"], order="F")
        return {k: _decode(v) for k, v in obj.items()}
    return obj


def dump(obj: Any, path: str | Path) -> None:
    """Write ``obj`` to ``path`` in the hex-float JSON format."""
    text = json.dumps(_encode(obj), allow_nan=False, indent=1)
    Path(path).write_text(text + "\n", encoding="utf-8")


def load(path: str | Path) -> Any:
    """Read a hex-float JSON file written by :func:`dump` or by R's ``hex_write_json``."""
    return _decode(json.loads(Path(path).read_text(encoding="utf-8")))
