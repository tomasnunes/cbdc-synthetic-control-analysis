# SPDX-License-Identifier: GPL-2.0-only
# Thread limits: multithreaded OpenBLAS stalled a run for more than 23 minutes.
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
export CBDC_OFFLINE := 1

.PHONY: test

test:
	uv run pytest
