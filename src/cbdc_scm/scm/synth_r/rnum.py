# SPDX-License-Identifier: GPL-2.0-only
# R 4.3.3, src/main/util.c and src/main/summary.c:
#   Copyright (C) 1997--2023 The R Core Team
#   Copyright (C) 1995, 1996 Robert Gentleman and Ross Ihaka
# R 4.3.3, src/library/utils/src/io.c:
#   Copyright (C) 1998-2022 The R Core Team.
#   Copyright (C) 1995,1996 Robert Gentleman and Ross Ihaka
# R 4.3.3, src/library/stats/src/cov.c:
#   Copyright (C) 1995-2018 The R Core Team
#   Copyright (C) 2003 The R Foundation
# Python translation, modified 2026. Copyright (C) 2026 Tomás Nunes.
# Ported from R 4.3.3: src/main/util.c (R_strtod5), src/library/utils/src/io.c
# (typeconvert, as read.csv calls it), src/main/summary.c (rsum and real_mean)
# and src/library/stats/src/cov.c (cov_complete1 and its MEAN macro, for var).
"""Bit-level emulation of the R numerical primitives that feed ``Synth``.

R ``Synth``'s outer optimisation is chaotic: a 1-ulp change in one input can
send ``optim``/``optimx`` to a different local optimum. Reproducing R from the
raw CSV therefore needs the same doubles R computes:

- :func:`r_strtod` converts a field as ``read.csv`` does, through
  ``R_strtod5(..., exact = FALSE)``. It is not correctly rounded: the digits
  accumulate in a long double (a double on arm64 builds of R) and the result
  is divided by a power of ten built by repeated squaring, so a long mantissa
  or an inexact power of ten moves the last bit.
- :func:`r_sum` is ``sum(x)`` of doubles: added left to right (``np.sum``
  adds pairwise and ``math.fsum`` exactly, so both can differ in the last bit).
- :func:`r_mean` is ``mean.default``: sum / n, then one refinement pass
  ``s += sum(x - s) / n``; NAs are dropped first, as with ``na.rm = TRUE``.
- :func:`r_var` is ``var(x)``: the same two-pass mean, then
  ``sum((x - m)^2) / (n - 1)``, accumulated in order.

These assume an R build whose ``LDOUBLE`` is an IEEE double (true on arm64
macOS, which made the fixtures). x86_64 builds accumulate in 80-bit long
double, so their last bits can differ.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

_MAX_EXPONENT_PREFIX = 9999
_R_INT_MAX = 2147483647  # R's integers are 32-bit; -2^31 is NA_integer_


def _pow10_by_squaring(n: int) -> float:
    p10, fac = 10.0, 1.0
    while n:
        if n & 1:
            fac *= p10
        n >>= 1
        p10 *= p10
    return fac


def r_strtod(s: str) -> float:
    """One field as ``read.csv`` converts it to a double.

    ``type.convert(numerals = "allow.loss")`` makes a blank field or ``"NA"``
    NA (NaN here) and passes any other field to
    ``R_strtod5(field, &end, '.', NA = FALSE, exact = FALSE)``. Hex fields use
    ``float.fromhex``, which R matches while the hex mantissa fits in 53 bits.
    Raises ``ValueError`` when ``s`` is not a number.
    """
    p = s.strip()
    if p in ("", "NA"):
        return math.nan
    sign = 1.0
    if p[0] in "+-":
        sign = -1.0 if p[0] == "-" else 1.0
        p = p[1:]
    low = p.lower()
    if low == "nan":
        return math.nan
    if low in ("inf", "infinity"):
        return sign * math.inf
    if low.startswith("0x"):
        return sign * float.fromhex(p)

    i, n = 0, len(p)
    ans = 0.0
    ndigits = 0
    expn = 0
    while i < n and "0" <= p[i] <= "9":
        ans = 10 * ans + (ord(p[i]) - 48)
        i += 1
        ndigits += 1
    if i < n and p[i] == ".":
        i += 1
        while i < n and "0" <= p[i] <= "9":
            ans = 10 * ans + (ord(p[i]) - 48)
            i += 1
            ndigits += 1
            expn -= 1
    if ndigits == 0:
        raise ValueError(f"not a number: {s!r}")
    if i < n and p[i] in "eE":
        i += 1
        expsign = 1
        if i < n and p[i] in "+-":
            expsign = -1 if p[i] == "-" else 1
            i += 1
        e = 0
        while i < n and "0" <= p[i] <= "9":
            if e < _MAX_EXPONENT_PREFIX:
                e = e * 10 + (ord(p[i]) - 48)
            i += 1
        expn += expsign * e
    if i != n:
        raise ValueError(f"not a number: {s!r}")

    if expn + ndigits < -300:  # avoid unnecessary underflow
        for _ in range(ndigits):
            ans /= 10.0
        expn += ndigits
    if expn < -307:  # use underflow, not overflow
        p10, fac, k = 10.0, 1.0, -expn
        while k:
            if k & 1:
                fac /= p10
            k >>= 1
            p10 *= p10
        ans *= fac
    elif expn < 0:  # positive powers are exact
        ans /= _pow10_by_squaring(-expn)
    elif ans != 0.0:
        ans *= _pow10_by_squaring(expn)
    return sign * ans


def _is_integer_column(fields: list[str], values: list[float]) -> bool:
    return all(
        not math.isnan(v)
        and v.is_integer()
        and abs(v) <= _R_INT_MAX
        and "." not in f
        and "e" not in f.lower()
        for f, v in zip(fields, values, strict=True)
    )


def read_csv_like_r(path: str | Path) -> pd.DataFrame:
    """``read.csv(path)``: numeric columns parsed with :func:`r_strtod`.

    A column whose fields all parse is ``int64`` when every field is a plain
    integer in R's integer range (R's integer type), else ``float64`` with NaN
    for NA. Other columns keep their strings. Unlike R, an integer column with
    NAs becomes ``float64`` and an all-NA column (R: logical) ``float64`` NaN.
    """
    with open(path, newline="", encoding="utf-8") as fh:
        header, *body = [row for row in csv.reader(fh) if row]  # blank.lines.skip
    out: dict[str, object] = {}
    for j, name in enumerate(header):
        fields = [row[j] for row in body]
        try:
            values = [r_strtod(f) for f in fields]
        except ValueError:
            out[name] = fields
            continue
        if _is_integer_column(fields, values):
            out[name] = np.array(values, dtype=np.int64)
        else:
            out[name] = np.array(values, dtype=np.float64)
    return pd.DataFrame(out)


def r_sum(x: Iterable[float]) -> float:
    """``sum(x)`` of a complete numeric vector, bit for bit."""
    s = 0.0
    for v in x:
        s += float(v)
    return s


def r_mean(x: Iterable[float]) -> float:
    """``mean(x, na.rm = TRUE)``, bit for bit."""
    values = [float(v) for v in x if not math.isnan(v)]
    n = len(values)
    if n == 0:
        return math.nan
    s = 0.0
    for v in values:
        s += v
    s /= n
    if math.isfinite(s):
        t = 0.0
        for v in values:
            t += v - s
        s += t / n
    return s


def r_var(x: Iterable[float]) -> float:
    """``var(x)`` of a complete numeric vector, bit for bit; NaN (R's NA) for
    fewer than 2 values."""
    values = [float(v) for v in x]
    if len(values) < 2:
        return math.nan
    m = r_mean(values)
    s = 0.0
    for v in values:
        d = v - m
        s += d * d
    return s / (len(values) - 1)
