# SPDX-License-Identifier: GPL-2.0-only
# The robustness runs that call synth(), in the pinned record library
# (`make r-robustness`), on the frozen thesis CSV:
#
#   robustness_levels.json  ADH with the nine covariates in levels, each
#                           averaged over the fit window, and the demeaned
#                           outcome; synth() with Synth's default optimizer
#                           ("default") and with optimx "All". The CSV stores
#                           0.0 for some missing 2010 values (docs/data.md). Set
#                           to NA, MS and AI have no T-bill or broad money at all
#                           and DO no T-bill, so dataprep cannot use them with
#                           those covariates:
#                             rule_A  all 9 covariates; MS, AI, DO dropped (12 donors)
#                             rule_B  7 covariates (no FITB_PA, no BANK_PREM_RATE);
#                                     MS, AI dropped (13 donors)
#                             as_is   placeholders kept as data, 9 covariates,
#                                     15 donors: invalid, reported once as such
#                           Each in two windows:
#                             full  covariates over 2010-2020, outcome FIDR_PA_DM
#                                   (demeaned over 2010-2020), fit 2010-2020,
#                                   plot 2010-2023
#                             cv    covariates over 2010-2015, outcome FIDR_PA
#                                   demeaned over 2010-2015, fit 2010-2015, plot
#                                   2010-2020 (validation 2016-2020)
#                           Each case records the 2010 cells of MS, AI and DO
#                           that it handed to dataprep (cells_2010).
#   robustness_theory.json  the 11 demeaned outcome lags (FIDR_PA_DM 2010, ...,
#                           2020) as special predictors and no covariates,
#                           optimx "All" (the theory check, docs/methodology.md)
#
# Then rewrites tests/fixtures/SHA256SUMS (write_sha256sums, hexio.R).
# Usage, from reproduction/r inside the renv project:
#   Rscript robustness_runs.R <output root>

source("common.R")
check_record_library()
dirs <- record_dirs()

LEVEL_COVARIATES <- c("PCPI_IX_CH", "FILR_PA", "FISR_PA", "IR_SPREAD", "FITB_PA",
                      "BANK_PREM_RATE", "FM2_CH", "FM2_NGDP", "FM2_RES")
PLACEHOLDER_YEAR <- 2010L
PLACEHOLDER_UNITS <- c("MS", "AI", "DO")
PLACEHOLDER_VARIABLES <- c("FITB_PA", "BANK_PREM_RATE", "FM2_CH", "FM2_NGDP", "FM2_RES")
RULES <- list(
  rule_A = list(covariates = LEVEL_COVARIATES, drop = c("MS", "AI", "DO"), na = TRUE),
  rule_B = list(covariates = setdiff(LEVEL_COVARIATES, c("FITB_PA", "BANK_PREM_RATE")),
                drop = c("MS", "AI"), na = TRUE),
  as_is = list(covariates = LEVEL_COVARIATES, drop = character(), na = FALSE)
)
WINDOWS <- list(
  full = list(dependent = "FIDR_PA_DM", fit = 2010:2020, plot = 2010:2023),
  cv = list(dependent = "FIDR_PA_CV", fit = 2010:2015, plot = 2010:2020)
)

base <- load_cases()$thesis_main
thesis <- read_case_data(base)
units <- unique(thesis[, c("code", "country")])
codes <- setNames(units$code, units$country)

# The thesis CSV's 0.0 placeholders set to NA.
placeholders_to_na <- function(d) {
  cells <- d$year == PLACEHOLDER_YEAR & d$country %in% PLACEHOLDER_UNITS
  for (v in PLACEHOLDER_VARIABLES) d[cells & !is.na(d[[v]]) & d[[v]] == 0, v] <- NA
  d
}

# FIDR_PA_CV: FIDR_PA minus each unit's mean over the cross-validation fit years.
with_cv_outcome <- function(d) {
  fit <- d$year %in% WINDOWS$cv$fit
  m <- tapply(d$FIDR_PA[fit], d$code[fit], mean)
  d$FIDR_PA_CV <- d$FIDR_PA - unname(m[as.character(d$code)])
  d
}

cells_2010 <- function(d) {
  lapply(setNames(nm = PLACEHOLDER_UNITS), function(u) {
    row <- d[d$country == u & d$year == PLACEHOLDER_YEAR, ]
    lapply(setNames(nm = PLACEHOLDER_VARIABLES), function(v) hex_scalar(row[[v]]))
  })
}

# thesis_main with the rule's covariates and donors and the window's years.
levels_spec <- function(name, rule, window) {
  spec <- base
  spec$name <- name
  spec$predictors <- as.list(rule$covariates)
  spec$dependent <- window$dependent
  spec$controls <- as.list(setdiff(as.integer(unlist(base$controls)), codes[rule$drop]))
  spec$prior <- spec$optimize <- as.list(window$fit)
  spec$plot <- as.list(window$plot)
  spec$runs <- list("default", "All")
  spec
}

run_case <- function(spec, d) {
  dp <- case_dataprep(spec, d)
  runs <- list()
  for (label in unlist(spec$runs)) {
    run <- run_label(label, spec, dp)
    report_run(spec$name, label, run$so)
    runs[[label]] <- run_outputs(dp, run)
  }
  c(fixture_inputs(spec, dp), list(runs = runs))
}

## Levels -----------------------------------------------------------------------
cases <- list()
for (rule_name in names(RULES)) {
  rule <- RULES[[rule_name]]
  d <- with_cv_outcome(if (rule$na) placeholders_to_na(thesis) else thesis)
  for (window_name in names(WINDOWS)) {
    name <- paste(rule_name, window_name, sep = "_")
    spec <- levels_spec(name, rule, WINDOWS[[window_name]])
    cases[[name]] <- c(run_case(spec, d), list(cells_2010 = cells_2010(d)))
  }
}
hex_write_json(list(placeholder_year = hex_scalar(PLACEHOLDER_YEAR), cases = cases),
               file.path(dirs$fixtures, "robustness_levels.json"))

## Theory illustration ----------------------------------------------------------
theory <- base
theory$name <- "theory_outcome_lags"
theory$predictors <- list()
theory$special_predictors <- lapply(unlist(base$prior), function(y) list(base$dependent, list(y), "mean"))
hex_write_json(run_case(theory, thesis), file.path(dirs$fixtures, "robustness_theory.json"))

## SHA256SUMS (last) ------------------------------------------------------------
write_sha256sums(dirs$fixtures)
