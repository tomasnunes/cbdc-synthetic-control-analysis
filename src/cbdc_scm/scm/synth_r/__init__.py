# SPDX-License-Identifier: GPL-2.0-only
"""Faithful Python port of R ``Synth`` 1.1-8 (Abadie, Diamond & Hainmueller 2011).

Every deterministic step gives R's doubles bit for bit on an R build whose long
double is an IEEE double (R 4.3.3 on macOS arm64 made the fixtures):

- :mod:`.rnum`: ``read.csv``'s number parsing, ``mean`` and ``var``;
- :mod:`.dataprep`: ``Synth::dataprep``;
- :mod:`.scaling`: ``synth()``'s predictor scaling;
- :mod:`.roptim`: ``optim()``'s Nelder-Mead and BFGS, given the same objective.

:mod:`.ipop` (``kernlab::ipop``) and :mod:`.synth` (``synth()``, at a given V
or by its default V search) go through LAPACK and BLAS, so they match R closely
but not bit for bit; a search that BFGS decides can end measurably away from R.

:mod:`.degeneracy` flags predictors whose scaled values are rounding noise.
"""
