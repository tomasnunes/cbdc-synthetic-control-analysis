# SPDX-License-Identifier: GPL-2.0-only
# Shared helpers for the R record (`make r-record`): reading the case
# specifications, building Synth's dataprep, running synth() with optimx's
# per-method tables recorded, and packing hex-float fixtures.
#
# The record scripts run from reproduction/r, so the renv project is active,
# and take the output root as their first argument.

suppressPackageStartupMessages({
  library(Synth)
  library(jsonlite)
})
source("hexio.R")

if (!file.exists("renv.lock")) stop("run the R record scripts from reproduction/r")
REPO <- normalizePath(file.path("..", ".."))

# optimx "All" runs every optional method whose package is installed, so the
# published numbers need minqa (newuoa, bobyqa; without it placebo 12 changes)
# and the absence of these optimx Suggests.
FORBIDDEN_PACKAGES <- c("BB", "ucminf", "dfoptim", "lbfgsb3c", "subplex")

check_record_library <- function() {
  if (!requireNamespace("minqa", quietly = TRUE)) stop("minqa is not installed")
  present <- basename(find.package(FORBIDDEN_PACKAGES, quiet = TRUE))
  if (length(present)) {
    stop("forbidden packages are installed: ", paste(present, collapse = ", "),
         " (optimx \"All\" would run them and change the record)")
  }
  invisible(TRUE)
}

# The `make r-record` guard: inside this renv project, in sync with renv.lock,
# on the R version renv.lock records, with the record library checks above.
check_record_env <- function() {
  if (!identical(normalizePath(renv::project()), normalizePath(getwd()))) {
    stop("the renv project in reproduction/r is not active")
  }
  if (!isTRUE(renv::status()$synchronized)) {
    stop("the renv library is not in sync with renv.lock (see renv::status())")
  }
  locked <- jsonlite::read_json("renv.lock")$R$Version
  if (!identical(as.character(getRversion()), locked)) {
    stop("R ", getRversion(), " is running; renv.lock records R ", locked)
  }
  check_record_library()
}

# Output locations under the root given as the script's first argument.
record_dirs <- function() {
  args <- commandArgs(trailingOnly = TRUE)
  if (length(args) != 1L) stop("usage: Rscript <script>.R <output root>")
  root <- normalizePath(args[[1]], mustWork = FALSE)
  dirs <- list(
    root = root,
    fixtures = file.path(root, "tests", "fixtures"),
    results = file.path(root, "results", "thesis-as-published", "r")
  )
  for (d in dirs[c("fixtures", "results")]) dir.create(d, recursive = TRUE, showWarnings = FALSE)
  dirs
}

# reproduction/specs.json, the case list shared with Python, keyed by name.
load_cases <- function() {
  cases <- fromJSON(file.path(REPO, "reproduction", "specs.json"), simplifyVector = FALSE)$cases
  names(cases) <- vapply(cases, function(s) s$name, "")
  cases
}

# A case's CSV. A case with `demean` (years) re-demeans its dependent variable
# and predictors: each unit's series minus its mean over those years, with
# missing years skipped, as in the thesis CSV's own *_DM columns.
read_case_data <- function(spec) {
  data <- read.csv(file.path(REPO, spec$data))
  if (is.null(spec$demean)) return(data)
  units <- data[[spec$unit_variable]]
  in_window <- data[[spec$time_variable]] %in% as_num(spec$demean)
  for (column in c(spec$dependent, unlist(spec$predictors))) {
    for (unit in unique(units)) {
      rows <- units == unit
      x <- data[[column]][rows]
      data[[column]][rows] <- x - mean(x[in_window[rows]], na.rm = TRUE)
    }
  }
  data
}

# A spec as read by load_cases(), ready for hex_write_json(): fromJSON(simplifyVector
# = FALSE) gives every JSON scalar as a length-1 atomic and every array as a list,
# so marking each atomic as a scalar writes the spec back in its JSON shape.
spec_json <- function(x) {
  if (is.null(x)) return(NULL)
  if (!is.list(x)) return(hex_scalar(x))
  out <- lapply(x, spec_json)
  names(out) <- names(x)
  out
}

as_num <- function(x) as.numeric(unlist(x))

case_dataprep <- function(spec, data = read_case_data(spec)) {
  special <- lapply(spec$special_predictors, function(sp) list(sp[[1]], as_num(sp[[2]]), sp[[3]]))
  if (!length(special)) special <- NULL
  invisible(capture.output(dp <- dataprep(
    foo = data, predictors = unlist(spec$predictors), predictors.op = "mean",
    special.predictors = special, dependent = spec$dependent,
    unit.variable = spec$unit_variable, unit.names.variable = spec$unit_names_variable,
    time.variable = spec$time_variable, treatment.identifier = spec$treated,
    controls.identifier = as_num(spec$controls), time.predictors.prior = as_num(spec$prior),
    time.optimize.ssr = as_num(spec$optimize), time.plot = as_num(spec$plot)
  )))
  dp
}

# synth()'s predictor scaling, copied from Synth 1.1-8 R/synth.R.
synth_scaling <- function(X0, X1) {
  big.dataframe <- cbind(X0, X1)
  divisor <- sqrt(apply(big.dataframe, 1, var))
  scaled.matrix <- t(t(big.dataframe) %*% (1/(divisor) * diag(rep(dim(big.dataframe)[1], 1))))
  list(X0 = scaled.matrix[, seq_len(ncol(X0)), drop = FALSE],
       X1 = scaled.matrix[, ncol(scaled.matrix), drop = FALSE])
}

# Run Synth::synth and record the result of each optimx() call it makes. A
# copy of synth() runs in an environment that shadows optimx() with a
# pass-through wrapper, so the arithmetic is Synth's own.
run_synth <- function(dp = NULL, ...) {
  calls <- list()
  shadow <- new.env(parent = asNamespace("Synth"))
  shadow$optimx <- function(par, ...) {
    result <- optimx::optimx(par = par, ...)
    calls[[length(calls) + 1L]] <<- list(start = par, result = result)
    result
  }
  synth_copy <- Synth::synth
  environment(synth_copy) <- shadow
  invisible(capture.output(so <- synth_copy(data.prep.obj = dp, verbose = FALSE, ...)))
  list(so = so, optimx = calls)
}

# One optimx() call: start vector and, per method, value, counts, convcode and
# par (rows = methods). xtime (timing) and kkt1/kkt2 (not computed) are left out.
optimx_table <- function(call) {
  tab <- as.data.frame(call$result)
  npar <- length(call$start)
  list(
    start = as.numeric(call$start),
    method = rownames(tab),
    value = as.numeric(tab$value),
    fevals = as.integer(tab$fevals),
    gevals = as.integer(tab$gevals),
    niter = as.integer(tab$niter),
    convcode = as.integer(tab$convcode),
    par = unname(as.matrix(tab[, seq_len(npar), drop = FALSE]))
  )
}

# The dataprep output, with names and ids.
dataprep_fields <- function(dp) {
  nn <- dp$names.and.numbers
  list(
    X0 = unname(dp$X0), X1 = unname(dp$X1), Z0 = unname(dp$Z0), Z1 = unname(dp$Z1),
    Y0plot = unname(dp$Y0plot), Y1plot = unname(dp$Y1plot),
    predictor_names = rownames(dp$X0),
    treated_id = hex_scalar(as.integer(nn[1, 2])),
    treated_name = hex_scalar(as.character(nn[1, 1])),
    control_ids = as.integer(colnames(dp$X0)),
    control_names = as.character(nn[-1, 1]),
    optimize_years = as.integer(rownames(dp$Z0)),
    plot_years = as.integer(rownames(dp$Y0plot))
  )
}

# Top level of a synth fixture: the case, its spec, and synth()'s inputs.
fixture_inputs <- function(spec, dp) {
  scaled <- synth_scaling(dp$X0, dp$X1)
  c(list(name = hex_scalar(spec$name), spec = spec_json(spec)), dataprep_fields(dp),
    list(X0_scaled = unname(scaled$X0), X1_scaled = unname(scaled$X1)))
}

# Labels for the results/thesis-as-published/r files (no input matrices).
result_labels <- function(spec, dp) {
  f <- dataprep_fields(dp)
  c(list(name = hex_scalar(spec$name)),
    f[c("predictor_names", "treated_id", "treated_name", "control_ids", "control_names", "plot_years")])
}

# The outcome fields of one run.
outcome_fields <- function(dp, so) {
  synthetic <- as.numeric(dp$Y0plot %*% so$solution.w)
  list(
    solution_w = as.numeric(so$solution.w),
    solution_v = as.numeric(so$solution.v),
    loss_v = hex_scalar(as.numeric(so$loss.v)),
    loss_w = hex_scalar(as.numeric(so$loss.w)),
    synthetic = synthetic,
    gap = as.numeric(dp$Y1plot) - synthetic
  )
}

# Outcome fields plus optimx's per-method tables, named by synth()'s two
# starts (equal weights, then the regression-based start).
run_outputs <- function(dp, run) {
  out <- outcome_fields(dp, run$so)
  if (length(run$optimx)) {
    tables <- lapply(run$optimx, optimx_table)
    names(tables) <- c("equal_weights", "regression")[seq_along(tables)]
    out$optimx <- tables
  }
  out
}

# Run one labelled synth() call of a case (labels as in src/cbdc_scm/specs.py).
# `train_v` is the germany_train default_adhipop V; `...` goes to synth().
run_label <- function(label, spec, dp, train_v = NULL, ...) {
  switch(label,
    All = run_synth(dp, optimxmethod = "All"),
    default = run_synth(dp, ...),
    default_adhipop = run_synth(dp, Margin.ipop = spec$ipop$margin,
                                Sigf.ipop = spec$ipop$sigf, Bound.ipop = spec$ipop$bound),
    customV_from_train = {
      if (is.null(train_v)) stop("customV_from_train needs the germany_train V")
      run_synth(dp, custom.v = train_v)
    },
    stop("unknown run label ", label)
  )
}

report_run <- function(name, label, so) {
  cat(sprintf("%s %s: loss_v = %.13g\n", name, label, as.numeric(so$loss.v)))
}
