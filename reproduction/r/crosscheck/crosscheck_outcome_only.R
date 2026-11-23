# SPDX-License-Identifier: GPL-2.0-only
# Independent solvers for the outcome-only estimator (spec §6B), in their own
# renv project so that installing them cannot change the record library. The
# outcome is demeaned by each unit's mean over the fit years, as in Python.
#
#   crosscheck_quadprog.json         quadprog::solve.QP on D + eps I (D = Z0'Z0,
#                                    eps = 1e-12 * mean(diag(D)); D is singular
#                                    because demeaned columns sum to zero), then
#                                    w <- pmax(w, 0) / sum: the thesis main fit,
#                                    the 15 placebos (each donor treated, the
#                                    other 15 units as donors) and the 2014-2020
#                                    window, each demeaned over its own fit years
#   crosscheck_quadprog_<case>.json  the same solver on basque, prop99 and
#                                    germany (specs.json germany_main), demeaned
#                                    over the case's time.optimize.ssr years
#   crosscheck_augsynth.json         augsynth (GitHub, commit AUGSYNTH_SHA) with
#                                    progfunc = "None", fixedeff = TRUE, on the
#                                    thesis data from 2010, t_int = 2021
#
# Then rewrites tests/fixtures/SHA256SUMS (write_sha256sums, ../hexio.R).
# Usage, from reproduction/r/crosscheck inside its renv project:
#   Rscript crosscheck_outcome_only.R <output root>

suppressPackageStartupMessages({
  library(quadprog)
  library(augsynth)
  library(jsonlite)
})
source(file.path("..", "hexio.R"))

if (!file.exists("renv.lock")) stop("run the cross-check from reproduction/r/crosscheck")
REPO <- normalizePath(file.path("..", "..", ".."))
AUGSYNTH_SHA <- "7a90ea48877fae7925a72cb50bc03a315bc7c042"
EPS_FACTOR <- 1e-12
THESIS_CSV <- "data/thesis-2024-05-15/synthetic-control-dataset-bahamas-yearly.csv"
TREATED <- "BS"
FIT <- 2010:2020
POST <- 2021:2023
WINDOW <- 2014:2020
CANONICAL <- c(basque = "basque", prop99 = "prop99", germany = "germany_main")

if (!identical(packageDescription("augsynth")$RemoteSha, AUGSYNTH_SHA)) {
  stop("augsynth is not installed at commit ", AUGSYNTH_SHA, " (see renv::status())")
}
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("usage: Rscript crosscheck_outcome_only.R <output root>")
fixtures <- file.path(normalizePath(args[[1]], mustWork = FALSE), "tests", "fixtures")
dir.create(fixtures, recursive = TRUE, showWarnings = FALSE)

# Years x units outcome matrix, with units named as character labels.
wide <- function(d, time, unit, outcome) {
  years <- sort(unique(d[[time]]))
  units <- unique(d[[unit]])
  Y <- matrix(NA_real_, length(years), length(units),
              dimnames = list(as.character(years), as.character(units)))
  Y[cbind(match(d[[time]], years), match(d[[unit]], units))] <- d[[outcome]]
  Y
}

# Outcome-only weights by quadprog, Y demeaned over the fit years.
qp_fit <- function(Y, treated, donors, fit_years, plot_years) {
  fit <- as.character(fit_years)
  Yd <- sweep(Y, 2, colMeans(Y[fit, , drop = FALSE]))
  Z0 <- Yd[fit, donors, drop = FALSE]
  Z1 <- Yd[fit, treated]
  D <- crossprod(Z0)
  D <- D + diag(EPS_FACTOR * mean(diag(D)), ncol(D))
  J <- length(donors)
  qp <- solve.QP(D, crossprod(Z0, Z1), cbind(rep(1, J), diag(J)), c(1, rep(0, J)), meq = 1)
  w <- pmax(qp$solution, 0)
  w <- w / sum(w)
  list(w = w, synthetic = as.numeric(Yd[as.character(plot_years), donors, drop = FALSE] %*% w))
}

## Thesis fits ------------------------------------------------------------------
thesis <- read.csv(file.path(REPO, THESIS_CSV))
Y <- wide(thesis, "year", "country", "FIDR_PA")
units <- colnames(Y)

thesis_run <- function(treated, fit_years) {
  donors <- setdiff(units, treated)
  plot_years <- c(fit_years, POST)
  fit <- qp_fit(Y, treated, donors, fit_years, plot_years)
  list(treated = hex_scalar(treated), donors = donors,
       demean_years = as.integer(fit_years), fit_years = as.integer(fit_years),
       plot_years = as.integer(plot_years), w = fit$w, synthetic = fit$synthetic)
}
runs <- list(main = thesis_run(TREATED, FIT), window_2014 = thesis_run(TREATED, WINDOW))
for (u in setdiff(units, TREATED)) runs[[paste0("placebo_", u)]] <- thesis_run(u, FIT)
hex_write_json(
  list(data = hex_scalar(THESIS_CSV), outcome = hex_scalar("FIDR_PA"),
       epsilon_factor = hex_scalar(EPS_FACTOR), runs = runs),
  file.path(fixtures, "crosscheck_quadprog.json")
)

## Canonical cases --------------------------------------------------------------
cases <- fromJSON(file.path(REPO, "reproduction", "specs.json"), simplifyVector = FALSE)$cases
names(cases) <- vapply(cases, function(s) s$name, "")
for (name in names(CANONICAL)) {
  spec <- cases[[CANONICAL[[name]]]]
  data <- read.csv(file.path(REPO, spec$data))
  Yc <- wide(data, spec$time_variable, spec$unit_variable, spec$dependent)
  fit_years <- as.integer(unlist(spec$optimize))
  donors <- as.integer(unlist(spec$controls))
  fit <- qp_fit(Yc, as.character(spec$treated), as.character(donors), fit_years, fit_years)
  hex_write_json(
    list(case = hex_scalar(spec$name), data = hex_scalar(spec$data),
         dependent = hex_scalar(spec$dependent), treated = hex_scalar(as.integer(spec$treated)),
         donors = donors, demean_years = fit_years, fit_years = fit_years,
         epsilon_factor = hex_scalar(EPS_FACTOR), runs = list(quadprog = list(w = fit$w))),
    file.path(fixtures, paste0("crosscheck_quadprog_", name, ".json"))
  )
}

## augsynth ---------------------------------------------------------------------
d <- thesis[thesis$year >= min(FIT), c("country", "year", "FIDR_PA")]
d$treated <- as.integer(d$country == TREATED & d$year >= min(POST))
asyn <- suppressMessages(augsynth(FIDR_PA ~ treated, country, year, data = d,
                                  t_int = min(POST), progfunc = "None", fixedeff = TRUE))
hex_write_json(
  list(package = hex_scalar("augsynth"), version = hex_scalar(packageDescription("augsynth")$Version),
       github_sha = hex_scalar(AUGSYNTH_SHA), data = hex_scalar(THESIS_CSV),
       call = hex_scalar(paste0('augsynth(FIDR_PA ~ treated, country, year, data = <thesis, year >= 2010>, ',
                                't_int = 2021, progfunc = "None", fixedeff = TRUE)')),
       runs = list(main = list(treated = hex_scalar(TREATED), donors = rownames(asyn$weights),
                               w = as.numeric(asyn$weights),
                               l2_imbalance = hex_scalar(as.numeric(asyn$l2_imbalance))))),
  file.path(fixtures, "crosscheck_augsynth.json")
)

## SHA256SUMS (last) ------------------------------------------------------------
write_sha256sums(fixtures)
