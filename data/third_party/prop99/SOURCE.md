# California Proposition 99 tobacco data (Abadie, Diamond and Hainmueller 2010)

`data.csv` is the `smoking` data set shipped with the R package tidysynth
0.2.1, with an integer state code added.

| | |
|---|---|
| Source | R package tidysynth 0.2.1, file `data/smoking.rda` (sha256 `a946d153e8faee62e6deba7a16db6f4c1251d9e56d5b41de7e79a593eb8110d9`): <https://cran.r-project.org/src/contrib/tidysynth_0.2.1.tar.gz> (tarball sha256 `046b416b437dd2f3d5610ac6a594db1c941c3cf9c208becfdfed0a76ce553281`; it moves to <https://cran.r-project.org/src/contrib/Archive/tidysynth/> once a newer version is released) |
| DOI | [10.32614/CRAN.package.tidysynth](https://doi.org/10.32614/CRAN.package.tidysynth) |
| Version | 0.2.1 (on CRAN 2025-03-24) |
| Retrieved | 2026-11-22 |
| Licence | MIT, the licence of tidysynth (`LICENSE`: year 2020, copyright holder Eric Dunford). Full text below. |
| Contents | 1209 rows: 39 states (`state` 1–39; 3 is California), 1970–2000 |
| sha256 of `data.csv` | `82724c0701d3892e941a208d2c5fe9eb554f07cd17e8e985476efabaffc24885` |

Original study: Abadie, A., Diamond, A. and Hainmueller, J. (2010). Synthetic
control methods for comparative case studies: estimating the effect of
California's tobacco control program. *Journal of the American Statistical
Association* 105(490), 493–505.
[doi:10.1198/jasa.2009.ap08746](https://doi.org/10.1198/jasa.2009.ap08746)

## Transformation

- tidysynth's `state` column holds the state name. It is renamed
  `statename`.
- A new integer column `state` numbers the states 1–39 in alphabetical order
  of their names (C-locale order), so California is 3. These are the state
  codes of the Stata copy checked below.
- Every other column, and the row order, is as in tidysynth. Numbers are
  written by R's `write.csv` (15 significant digits), missing values as `NA`.

## Script

Run in an empty directory, with R (4.3.3 was used):

```sh
curl -fsSLO https://cran.r-project.org/src/contrib/tidysynth_0.2.1.tar.gz
tar -xzf tidysynth_0.2.1.tar.gz tidysynth/data/smoking.rda
Rscript -e '
load("tidysynth/data/smoking.rda")
smoking <- as.data.frame(smoking)
states <- sort(unique(smoking$state), method = "radix")
out <- data.frame(state = match(smoking$state, states), statename = smoking$state,
                  smoking[c("year", "cigsale", "lnincome", "beer", "age15to24", "retprice")])
stopifnot(length(states) == 39, states[3] == "California")
write.csv(out, "data.csv", row.names = FALSE)
'
```

## Check against the Stata copy

`data.csv` was checked against `smoking.dta` from the Stata `synth` package
on SSC (<http://fmwww.bc.edu/repec/bocode/s/smoking.dta>, sha256
`3a9b6ead5803a86b0f22adc3fb71fac5ed2a8eba6620f745660a520acf3d68b5`, package
distribution date 2026-04-30):

- state codes, state names, years and missing cells are identical;
- every value agrees to within 1e-6 relative, the bound required here. The
  largest relative difference is 5.2e-15 (`lnincome`). tidysynth's numbers
  equal the Stata file's single-precision values exactly; the residual comes
  from `write.csv`'s 15 significant digits.

The check, run next to `data.csv` and `smoking.dta`, with the R package
haven:

```r
library(haven)
dta <- read_dta("smoking.dta")
csv <- read.csv("data.csv")
stopifnot(identical(as.integer(zap_labels(dta$state)), csv$state),
          identical(as.character(as_factor(dta$state)), csv$statename),
          identical(as.numeric(dta$year), as.numeric(csv$year)))
for (v in c("cigsale", "lnincome", "beer", "age15to24", "retprice")) {
  a <- as.numeric(dta[[v]]); b <- csv[[v]]
  stopifnot(identical(is.na(a), is.na(b)), all(abs(a - b) <= 1e-6 * abs(a), na.rm = TRUE))
  cat(sprintf("%-9s max relative difference %.3g\n", v, max(abs(a - b) / abs(a), na.rm = TRUE)))
}
```

## Licence text (tidysynth)

```
MIT License

Copyright (c) 2020 Eric Dunford

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
