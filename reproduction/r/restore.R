# SPDX-License-Identifier: GPL-2.0-only
# `make r-restore`: the record library exactly as renv.lock pins it.
#
# renv::restore() also installs what a package lists under LinkingTo, so it
# installs testthat for nloptr; the current testthat needs a newer jsonlite
# than renv.lock pins, and renv installs that instead. So: restore, remove
# every package renv.lock does not record (testthat included, which
# renv/settings.json ignores), then restore again to put the pinned versions
# back.

renv::restore(prompt = FALSE)
lib <- renv::paths$library()
recorded <- names(renv::lockfile_read()$Packages)
extra <- setdiff(rownames(installed.packages(lib.loc = lib)), recorded)
if (length(extra)) remove.packages(extra, lib = lib)
renv::restore(prompt = FALSE)
