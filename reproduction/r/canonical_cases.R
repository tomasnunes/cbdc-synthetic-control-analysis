# SPDX-License-Identifier: GPL-2.0-only
# Canonical fixtures for the Python port of Synth 1.1-8: R's own numbers on
# published SCM cases and on the building blocks the port must match bit for
# bit. Reads reproduction/specs.json and the CSVs with read.csv (never .dta).
#
# Writes to tests/fixtures/:
#   parsed_<dataset>.json   read.csv's value of every numeric cell (thesis,
#                           basque, prop99, germany)
#   dataprep_<case>.json    dataprep() output (thesis_main, basque, prop99,
#                           germany_train, germany_main)
#   rosenbrock_n<n>.json    optim() Nelder-Mead and BFGS on Rosenbrock, n = 2, 4, 9
#   <case>.json             synth() runs by label:
#     basque, prop99, germany_main   "default" (Basque passes method = "BFGS",
#                                    as in ?synth; Synth 1.1-8 ignores it)
#     germany_train                  "default_adhipop" (ADH's ipop settings)
#     germany_cv                     "customV_from_train" (ADH 2015's
#                                    cross-validation: V from germany_train)
# Usage, from reproduction/r inside the renv project:
#   Rscript canonical_cases.R <output root>

source("common.R")
check_record_library()
dirs <- record_dirs()
cases <- load_cases()

fixture_path <- function(name) file.path(dirs$fixtures, paste0(name, ".json"))

## read.csv, cell by cell ---------------------------------------------------
parsed_sources <- c(thesis = "thesis_main", basque = "basque", prop99 = "prop99",
                    germany = "germany_main")
for (ds in names(parsed_sources)) {
  spec <- cases[[parsed_sources[[ds]]]]
  d <- read_case_data(spec)
  numeric_cols <- names(d)[vapply(d, is.numeric, NA)]
  columns <- lapply(d[numeric_cols], function(x) list(type = hex_scalar(typeof(x)), values = x))
  hex_write_json(list(data = hex_scalar(spec$data), nrow = hex_scalar(nrow(d)),
                      runs = list(read.csv = list(columns = columns))),
                 fixture_path(paste0("parsed_", ds)))
}

## dataprep -----------------------------------------------------------------
for (name in c("thesis_main", "basque", "prop99", "germany_train", "germany_main")) {
  spec <- cases[[name]]
  hex_write_json(list(name = hex_scalar(name), spec = spec_json(spec),
                      runs = list(dataprep = dataprep_fields(case_dataprep(spec)))),
                 fixture_path(paste0("dataprep_", name)))
}

## optim on Rosenbrock --------------------------------------------------------
rosenbrock <- function(x) {
  n <- length(x)
  sum(100 * (x[-1] - x[-n]^2)^2 + (1 - x[-n])^2)
}
scalars <- function(ctl) lapply(ctl, function(v) if (length(v) == 1L) hex_scalar(v) else v)
for (n in c(2L, 4L, 9L)) {
  start <- rep(c(-1.2, 1), length.out = n)
  # R's optim() defaults, stated explicitly; BFGS uses its finite-difference
  # gradient (gr = NULL) with step ndeps.
  controls <- list(
    "Nelder-Mead" = list(maxit = 500L, reltol = sqrt(.Machine$double.eps), abstol = -Inf,
                         alpha = 1, beta = 0.5, gamma = 2),
    BFGS = list(maxit = 100L, reltol = sqrt(.Machine$double.eps), abstol = -Inf,
                ndeps = rep(1e-3, n))
  )
  runs <- lapply(setNames(names(controls), names(controls)), function(method) {
    r <- optim(start, rosenbrock, method = method, control = controls[[method]])
    list(value = hex_scalar(r$value), par = r$par,
         fevals = hex_scalar(as.integer(r$counts[["function"]])),
         gevals = hex_scalar(as.integer(r$counts[["gradient"]])),
         convergence = hex_scalar(as.integer(r$convergence)))
  })
  hex_write_json(list(n = hex_scalar(n), fn = hex_scalar(paste(deparse(rosenbrock), collapse = "\n")),
                      start = start, control = lapply(controls, scalars), runs = runs),
                 fixture_path(sprintf("rosenbrock_n%d", n)))
}

## synth() on the canonical cases ---------------------------------------------
synth_args <- list(basque = list(method = "BFGS"))
train_v <- NULL
for (name in c("basque", "prop99", "germany_main", "germany_train", "germany_cv")) {
  spec <- cases[[name]]
  dp <- case_dataprep(spec)
  runs <- list()
  for (label in unlist(spec$runs)) {
    run <- do.call(run_label, c(list(label, spec, dp, train_v = train_v), synth_args[[name]]))
    report_run(name, label, run$so)
    runs[[label]] <- run_outputs(dp, run)
  }
  if (name == "germany_train") train_v <- runs$default_adhipop$solution_v
  hex_write_json(c(fixture_inputs(spec, dp), list(runs = runs)), fixture_path(name))
}
