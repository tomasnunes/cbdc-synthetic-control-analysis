# SPDX-License-Identifier: GPL-2.0-only
"""Faithful Python port of R ``Synth`` 1.1.8 (Abadie, Diamond & Hainmueller 2011).

Every deterministic step gives R's doubles bit for bit on an R build whose long
double is an IEEE double (R 4.3.3 on macOS arm64 made the fixtures):

- :mod:`.rnum`: ``read.csv``'s number parsing, ``mean`` and ``var``;
- :mod:`.dataprep`: ``Synth::dataprep``;
- :mod:`.scaling`: ``synth()``'s predictor scaling.

:mod:`.ipop` (``kernlab::ipop``) and :mod:`.synth` (``synth()`` at a given V)
go through LAPACK and BLAS, so they match R closely but not bit for bit.

:mod:`.degeneracy` flags predictors whose scaled values are rounding noise.
"""
