# SPDX-License-Identifier: GPL-2.0-only
# Hex-float JSON writer; same format as src/cbdc_scm/scm/hexio.py.
#
# numeric -> "%a" hex string; NA -> null; NaN/Inf/-Inf -> "nan"/"inf"/"-inf";
# matrix/array -> {"__ndarray__": [...], "shape": [...]} (R is column-major, so
# as.vector order is already the stored order); named list -> object; unnamed
# list or atomic vector of length > 1 -> array; length-1 atomic -> scalar.
# Wrap a length-1 vector in list() to force an array.

hex_encode_number <- function(x) {
  if (is.na(x) && !is.nan(x)) return(NULL)
  if (is.nan(x)) return("nan")
  if (is.infinite(x)) return(if (x > 0) "inf" else "-inf")
  sprintf("%a", x)
}

hex_encode <- function(x) {
  if (is.null(x)) return(NULL)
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
  one <- function(v) {
    if (is.character(v)) return(if (is.na(v)) NULL else v)
    if (is.logical(v)) return(if (is.na(v)) NULL else v)
    if (is.integer(v)) return(if (is.na(v)) NULL else v)
    if (is.numeric(v)) return(hex_encode_number(as.double(v)))
    stop("cannot encode ", class(v)[1])
  }
  if (length(x) == 1L) return(one(x))
  lapply(x, one)
}

hex_write_json <- function(x, path) {
  json <- jsonlite::toJSON(hex_encode(x), auto_unbox = TRUE, null = "null",
                           digits = NA, pretty = TRUE)
  writeLines(json, path)
  invisible(path)
}
