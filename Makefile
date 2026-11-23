# SPDX-License-Identifier: GPL-2.0-only
# Thread limits: multithreaded OpenBLAS stalled a run for more than 23 minutes.
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
export CBDC_OFFLINE := 1

# The R record writes under RECORD_OUT (default: this repository).
RECORD_OUT ?= $(CURDIR)
R_PROJECT := reproduction/r
RSCRIPT := cd $(R_PROJECT) && TZ=UTC LC_ALL=C Rscript

.PHONY: test reproduce update fetch r-record

test:
	uv run pytest

# The analyses, from committed data, into CBDC_RESULTS_DIR if set, else results/.
reproduce:
	uv run python analysis/01_thesis_as_published.py
	uv run python analysis/02_thesis_corrected.py
	uv run python analysis/03_build_panel.py
	uv run python analysis/04_update.py

# The post-thesis update from the committed raw snapshot (data/raw/CURRENT).
update:
	uv run python analysis/03_build_panel.py
	uv run python analysis/04_update.py

# Live pull from the IMF and the World Bank into data/raw/<UTC date>/, then
# data/raw/CURRENT names it. The only target that uses the network, so it
# unsets CBDC_OFFLINE for this recipe alone.
fetch:
	env -u CBDC_OFFLINE uv run python -m cbdc_scm.data.snapshot

# The as-published thesis record and the canonical fixtures. Only on Darwin
# arm64 (CBDC_FAKE_UNAME overrides `uname -sm`, for the guard test) and only
# inside the pinned renv project; both checks run before anything is written.
r-record:
	@platform="$${CBDC_FAKE_UNAME:-$$(uname -sm)}"; \
	if [ "$$platform" != "Darwin arm64" ]; then \
	  echo "r-record: refusing to run on '$$platform'; the R record is made only on Darwin arm64" >&2; \
	  exit 1; \
	fi
	@$(RSCRIPT) -e 'source("common.R"); check_record_env()'
	$(RSCRIPT) thesis_as_published.R "$(abspath $(RECORD_OUT))"
	$(RSCRIPT) canonical_cases.R "$(abspath $(RECORD_OUT))"
	$(RSCRIPT) sensitivity_cases.R "$(abspath $(RECORD_OUT))"
	$(RSCRIPT) export_fixtures.R "$(abspath $(RECORD_OUT))"
