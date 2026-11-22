# SPDX-License-Identifier: GPL-2.0-only
# Last step of `make r-record`. Writes the trace of the environment that made
# the record, then rewrites tests/fixtures/SHA256SUMS:
#   reproduction/r/sessioninfo.txt       sessionInfo() with TZ=UTC, without the
#                                        "Running under" (OS version) and
#                                        time-zone lines
#   reproduction/r/library_manifest.txt  each package in the renv project
#                                        library: version, Built field, and the
#                                        sha256 of every file under its libs/
#   tests/fixtures/SHA256SUMS            via write_sha256sums() (hexio.R)
# Usage, from reproduction/r inside the renv project:
#   Rscript export_fixtures.R <output root>

source("common.R")
check_record_library()  # also loads minqa, so sessionInfo() lists it
dirs <- record_dirs()
trace_dir <- file.path(dirs$root, "reproduction", "r")
dir.create(trace_dir, recursive = TRUE, showWarnings = FALSE)

## sessioninfo.txt --------------------------------------------------------------
Sys.setenv(TZ = "UTC")
info <- capture.output(print(sessionInfo()))
info <- info[!grepl("^(Running under|time zone|tzcode source):", info)]
info <- info[!(info == "" & c(FALSE, head(info, -1L) == ""))]  # one blank line where a block went
writeLines(info, file.path(trace_dir, "sessioninfo.txt"))

## library_manifest.txt ---------------------------------------------------------
lib <- renv::paths$library()
manifest <- c(
  "# The record library: every package in the renv project library, with its",
  "# version, its DESCRIPTION Built field, and the sha256 of every file under",
  "# its libs/ (paths relative to the package directory)."
)
for (pkg in sort(rownames(installed.packages(lib.loc = lib)), method = "radix")) {
  desc <- packageDescription(pkg, lib.loc = lib, fields = c("Version", "Built"))
  libs <- file.path(lib, pkg, "libs")
  files <- sort(list.files(libs, recursive = TRUE, all.files = TRUE), method = "radix")
  hashes <- if (length(files)) {
    paste0("  ", sha256_files(file.path(libs, files)), "  libs/", files)
  } else {
    "  (no libs/)"
  }
  manifest <- c(manifest, "", paste(pkg, desc$Version), paste0("  Built: ", desc$Built), hashes)
}
writeLines(manifest, file.path(trace_dir, "library_manifest.txt"))

## SHA256SUMS (last) ------------------------------------------------------------
write_sha256sums(dirs$fixtures)
