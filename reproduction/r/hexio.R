# SPDX-License-Identifier: GPL-2.0-only
# Hex-float JSON writer; same format as src/cbdc_scm/scm/hexio.py. Also
# write_sha256sums(), which rewrites tests/fixtures/SHA256SUMS.
#
# numeric -> "%a" hex string; NA -> null; NaN/Inf/-Inf -> "nan"/"inf"/"-inf";
# matrix/array -> {"__ndarray__": [...], "shape": [...]} (R is column-major, so
# as.vector order is already the stored order); named list -> object; unnamed
# list -> array.
#
# A bare atomic vector is ALWAYS an array, at every length (0, 1, 2, ...), so a
# data-dependent length never changes the JSON type. Names on an atomic vector
# are dropped (use a named list for an object). A scalar must be requested
# explicitly: hex_scalar(x) (x of length 1), or jsonlite::unbox(x).

hex_scalar <- function(x) {
  if (length(x) != 1L || !is.atomic(x)) stop("hex_scalar needs a length-1 atomic")
  structure(list(value = unname(unclass(x))), class = "hex_scalar")
}

hex_encode_number <- function(x) {
  if (is.na(x) && !is.nan(x)) return(NULL)
  if (is.nan(x)) return("nan")
  if (is.infinite(x)) return(if (x > 0) "inf" else "-inf")
  sprintf("%a", x)
}

hex_encode <- function(x) {
  if (is.null(x)) return(NULL)
  if (inherits(x, "hex_scalar")) return(hex_encode_atomic(x$value))
  if (inherits(x, "scalar")) return(hex_encode_atomic(unname(unclass(x))))
  if (is.list(x)) {
    out <- lapply(x, hex_encode)
    if (!is.null(names(x))) names(out) <- names(x)
    return(out)
  }
  if (is.numeric(x) && !is.null(dim(x))) {
    return(list(
      `__ndarray__` = lapply(as.vector(as.double(x)), hex_encode_number),
      shape = as.list(dim(x))
    ))
  }
  lapply(unname(x), hex_encode_one)
}

hex_encode_one <- function(v) {
  if (is.character(v)) return(if (is.na(v)) NULL else v)
  if (is.logical(v)) return(if (is.na(v)) NULL else v)
  if (is.integer(v)) return(if (is.na(v)) NULL else v)
  if (is.numeric(v)) return(hex_encode_number(as.double(v)))
  stop("cannot encode ", class(v)[1])
}

hex_encode_atomic <- function(v) hex_encode_one(v)

hex_write_json <- function(x, path) {
  json <- jsonlite::toJSON(hex_encode(x), auto_unbox = TRUE, null = "null",
                           digits = NA, pretty = TRUE)
  writeLines(json, path)
  invisible(path)
}

# sha256 hex digest of each file, in order. R 4.3 has no sha256, so this calls
# the system's `shasum -a 256`.
sha256_files <- function(paths) {
  if (!length(paths)) return(character())
  out <- system2("shasum", c("-a", "256", shQuote(paths)), stdout = TRUE)
  if (!is.null(attr(out, "status")) || length(out) != length(paths)) {
    stop("shasum failed")
  }
  substr(out, 1L, 64L)
}

# Rewrite <fixtures_dir>/SHA256SUMS over every fixture file (hidden files and
# the manifest itself excluded), in `shasum -a 256` format, sorted bytewise.
# Every R make target that writes fixtures calls this last.
write_sha256sums <- function(fixtures_dir) {
  files <- list.files(fixtures_dir, recursive = TRUE)
  files <- sort(setdiff(files, "SHA256SUMS"), method = "radix")
  digests <- sha256_files(file.path(fixtures_dir, files))
  writeLines(paste0(digests, "  ", files), file.path(fixtures_dir, "SHA256SUMS"))
  invisible(files)
}
