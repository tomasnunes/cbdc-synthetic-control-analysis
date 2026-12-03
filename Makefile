# SPDX-License-Identifier: GPL-2.0-only
# Thread limits: multithreaded OpenBLAS stalled a run for more than 23 minutes.
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
export CBDC_OFFLINE := 1

# The R targets write under RECORD_OUT (default: this repository).
RECORD_OUT ?= $(CURDIR)
R_PROJECT := reproduction/r
RSCRIPT := cd $(R_PROJECT) && TZ=UTC LC_ALL=C Rscript
CROSSCHECK := cd $(R_PROJECT)/crosscheck && TZ=UTC LC_ALL=C Rscript

# Every R target runs only on Darwin arm64 (CBDC_FAKE_UNAME overrides
# `uname -sm`, for the guard test). Checked first, without R.
DARWIN_ARM64_ONLY = platform="$${CBDC_FAKE_UNAME:-$$(uname -sm)}"; \
	if [ "$$platform" != "Darwin arm64" ]; then \
	  echo "$@: refusing to run on '$$platform'; the R fixtures are made only on Darwin arm64" >&2; \
	  exit 1; \
	fi

.PHONY: all test reproduce check-results update fetch r-restore r-record r-robustness crosscheck-r

all: check-results test

test:
	uv run --frozen pytest

# The analyses, from committed data, into CBDC_RESULTS_DIR if set, else results/.
reproduce:
	uv run --frozen python analysis/01_thesis_as_published.py
	uv run --frozen python analysis/02_thesis_corrected.py
	uv run --frozen python analysis/03_build_panel.py
	uv run --frozen python analysis/04_update.py
	uv run --frozen python analysis/05_robustness.py

# `reproduce` into a fresh temporary directory, then compare it with the
# committed results (scripts/check_results.py): first the rebuilt panel with
# data/processed/, then everything else with results/. The directory is kept
# if a check fails.
check-results:
	@tmp=$$(mktemp -d) && echo "check-results: regenerating into $$tmp" && \
	CBDC_RESULTS_DIR=$$tmp $(MAKE) --no-print-directory reproduce && \
	uv run --frozen python scripts/check_results.py $$tmp/processed data/processed && \
	rm -r $$tmp/processed && \
	uv run --frozen python scripts/check_results.py $$tmp results && \
	rm -r $$tmp

# The post-thesis update from the committed raw snapshot (data/raw/CURRENT).
update:
	uv run --frozen python analysis/03_build_panel.py
	uv run --frozen python analysis/04_update.py

# Live pull from the IMF and the World Bank into data/raw/<UTC date>/, then
# data/raw/CURRENT names it. The only target that uses the network, so it
# unsets CBDC_OFFLINE for this recipe alone.
fetch:
	env -u CBDC_OFFLINE uv run --frozen python -m cbdc_scm.data.snapshot

# The pinned record library from renv.lock (downloads packages; see
# reproduction/r/restore.R for why it is not a plain renv::restore()).
r-restore:
	$(RSCRIPT) restore.R

# The as-published thesis record and the canonical fixtures, inside the pinned
# renv project; the platform and library checks run before anything is written.
r-record:
	@$(DARWIN_ARM64_ONLY)
	@$(RSCRIPT) -e 'source("common.R"); check_record_env()'
	$(RSCRIPT) thesis_as_published.R "$(abspath $(RECORD_OUT))"
	$(RSCRIPT) canonical_cases.R "$(abspath $(RECORD_OUT))"
	$(RSCRIPT) sensitivity_cases.R "$(abspath $(RECORD_OUT))"
	$(RSCRIPT) export_fixtures.R "$(abspath $(RECORD_OUT))"

# The robustness runs that call synth() (covariates in levels, the theory
# illustration), in the same pinned record library and with the same checks.
r-robustness:
	@$(DARWIN_ARM64_ONLY)
	@$(RSCRIPT) -e 'source("common.R"); check_record_env()'
	$(RSCRIPT) robustness_runs.R "$(abspath $(RECORD_OUT))"

# Independent solvers (quadprog, augsynth) for the outcome-only estimator, in
# their own renv project, which must be in sync with its renv.lock.
crosscheck-r:
	@$(DARWIN_ARM64_ONLY)
	@$(CROSSCHECK) -e 'if (!isTRUE(renv::status()$$synchronized)) stop("the crosscheck renv is not in sync with its renv.lock")'
	$(CROSSCHECK) crosscheck_outcome_only.R "$(abspath $(RECORD_OUT))"
