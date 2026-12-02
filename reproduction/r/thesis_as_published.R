# SPDX-License-Identifier: GPL-2.0-only
# 2026 reconstruction of the specification reported in the thesis; no
# committed 2024 script contains it (docs/replication-notes.md, section 5). It
# is validated by reproducing every published digit (main MSPE
# 0.01069564576876).
#
# The thesis runs, as reported: Synth 1.1-8 on the frozen thesis CSV, outcome
# FIDR_PA_DM, the nine *_DM predictors (each averaged over 2010-2020), fit
# 2010-2020, optimx "All". The cases come from reproduction/specs.json:
#   thesis_main             Bahamas (1) with donors 2-16, run "All"
#   thesis_loo_<code>       main without one positive-weight donor, "All"
#   thesis_placebo_<code>   each donor as the treated unit, the rest (Bahamas
#                           included) as donors, "All"
#   thesis_window_2014      fit 2014-2020, plot 2014-2023, "All"
#   thesis_window_2014_redemeaned
#                           the same, with the outcome and predictors
#                           re-demeaned over 2014-2020 (thesis Figure 5)
#   thesis_default_optim    main with Synth's default optimizer, "default"
#
# Writes tests/fixtures/<case>.json (inputs, outputs and optimx's per-method
# tables) and results/thesis-as-published/r/<case>.json (outcome fields).
# Usage, from reproduction/r inside the renv project:
#   Rscript thesis_as_published.R <output root>

source("common.R")
check_record_library()
dirs <- record_dirs()

cases <- load_cases()
cases <- cases[startsWith(names(cases), "thesis_")]

# The leave-one-out cases must be the main fit's donors with weight > 1e-3.
check_loo_cases <- function(w) {
  loo <- sort(as.integer(sub("thesis_loo_", "", grep("^thesis_loo_", names(cases), value = TRUE))))
  positive <- sort(as.integer(names(w)[w > 1e-3]))
  if (!identical(loo, positive)) {
    stop("specs.json leave-one-out cases (", paste(loo, collapse = ", "),
         ") differ from the main fit's positive-weight donors (",
         paste(positive, collapse = ", "), ")")
  }
}

for (name in names(cases)) {
  spec <- cases[[name]]
  dp <- case_dataprep(spec)
  runs <- list()
  for (label in unlist(spec$runs)) {
    run <- run_label(label, spec, dp)
    report_run(name, label, run$so)
    runs[[label]] <- run_outputs(dp, run)
  }
  if (name == "thesis_main") check_loo_cases(setNames(runs$All$solution_w, colnames(dp$X0)))
  hex_write_json(c(fixture_inputs(spec, dp), list(runs = runs)),
                 file.path(dirs$fixtures, paste0(name, ".json")))
  outcomes <- lapply(runs, function(r) r[names(r) != "optimx"])
  hex_write_json(c(result_labels(spec, dp), list(runs = outcomes)),
                 file.path(dirs$results, paste0(name, ".json")))
}
