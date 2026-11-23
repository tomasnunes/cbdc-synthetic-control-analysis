# SPDX-License-Identifier: GPL-2.0-only
# How fragile the published thesis fit is (docs/replication-notes.md, section
# 1). Each entry reruns the thesis main fit with one change and records loss_v,
# W, V and the 2023 gap:
#   decimal_roundtrip  X0, X1, Z0, Z1 written to decimal JSON with
#                      jsonlite::write_json(digits = NA), read back, and passed
#                      to synth(optimxmethod = "All") (inputs change by ~1e-15)
#   better_v           synth(custom.v = V*) on the CSV dataprep, with V* from
#                      inputs/better_v.json: a lower loss than the published one
#
# The optional scaling_division entry (X / sd instead of synth.R's X * (1/sd))
# is left out: the main run with that change does not reproduce the figure an
# earlier 2026 run reported, which came from a single nlminb run, not from
# synth()'s two-start optimx "All" search.
#
# Writes tests/fixtures/sensitivity.json and the same file to
# results/thesis-as-published/r/.
# Usage, from reproduction/r inside the renv project:
#   Rscript sensitivity_cases.R <output root>

source("common.R")
check_record_library()
dirs <- record_dirs()

GAP_YEAR <- 2023L
spec <- load_cases()$thesis_main
dp <- case_dataprep(spec)

# V* from its hex strings; refuse unless every value parsed exactly.
read_better_v <- function() {
  hex <- unlist(fromJSON(file.path("inputs", "better_v.json"), simplifyVector = FALSE)$V)
  v <- as.numeric(hex)
  canonical <- function(s) sub("\\.?0*p", "p", tolower(s))
  if (!identical(canonical(sprintf("%a", v)), canonical(hex))) stop("better_v.json did not parse exactly")
  v
}

entry <- function(so) {
  w <- as.numeric(so$solution.w)
  gap <- as.numeric(dp$Y1plot) - as.numeric(dp$Y0plot %*% w)
  list(loss_v = hex_scalar(as.numeric(so$loss.v)), solution_w = w,
       solution_v = as.numeric(so$solution.v),
       gap_2023 = hex_scalar(gap[as.integer(rownames(dp$Y0plot)) == GAP_YEAR]))
}

decimal <- tempfile(fileext = ".json")
write_json(list(X0 = unname(dp$X0), X1 = as.numeric(dp$X1), Z0 = unname(dp$Z0), Z1 = as.numeric(dp$Z1)),
           decimal, digits = NA)
m <- fromJSON(decimal, simplifyVector = TRUE)
unlink(decimal)

v_star <- read_better_v()
runs <- list(
  decimal_roundtrip = run_synth(X1 = matrix(m$X1, ncol = 1), X0 = m$X0,
                                Z1 = matrix(m$Z1, ncol = 1), Z0 = m$Z0, optimxmethod = "All"),
  better_v = run_synth(dp, custom.v = v_star)
)
for (label in names(runs)) report_run("sensitivity", label, runs[[label]]$so)

out <- list(base_case = hex_scalar(spec$name), gap_year = hex_scalar(GAP_YEAR), better_v = v_star,
            runs = lapply(runs, function(r) entry(r$so)))
hex_write_json(out, file.path(dirs$fixtures, "sensitivity.json"))
hex_write_json(out, file.path(dirs$results, "sensitivity.json"))
