# The Sand Dollar and Bahamian deposit rates

**Did the Bahamas' central bank digital currency change what banks pay on
deposits? There is no reliable evidence that it did.** Since 2023 the Bahamian
deposit rate has sat about 1 percentage point below its synthetic control, but
that gap rests on comparison countries that launched their own digital
currencies or lack a hard US-dollar peg, and in the placebo test it ranks
second of 16, behind one of those digital-currency countries.

[![CI](https://github.com/tomasnunes/cbdc-synthetic-control-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/tomasnunes/cbdc-synthetic-control-analysis/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24796719.svg)](https://doi.org/10.5281/zenodo.24796719)
[![Code: GPL-2.0-only](https://img.shields.io/badge/code-GPL--2.0--only-blue)](LICENSE)
[![Docs: CC BY 4.0](https://img.shields.io/badge/docs-CC%20BY%204.0-lightgrey)](LICENSE-docs)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue)](pyproject.toml)

This is the companion repository of a master's thesis on the Sand Dollar
([PDF](docs/thesis.pdf)). It reproduces every number the thesis published, shows
why they cannot be relied on, re-estimates the effect with a corrected method,
and updates it with data through 2024.

> **Arrived from the thesis?** The published numbers, reproduced exactly:
> [`results/thesis-as-published/`](results/thesis-as-published/). Read the
> [replication notes](#replication-notes-in-brief) before relying on them.

![Two panels, 2010 to 2024. Top: the Bahamas' demeaned deposit rate and its synthetic control track each other until 2020; afterwards the synthetic rises while the Bahamian rate stays flat. Bottom: the gap, near zero before 2021, falls to −1.19 pp in 2024.](results/update/path_and_gap.svg)

*The Bahamas against its outcome-only synthetic control, with the 2010-2020
weights held fixed through the update to 2024. The 2022 and 2024 values of
Trinidad and Tobago, which has 0.17 of the weight, average 3 and 11 months.
Data: [`results/update/`](results/update/).*

## The question, the method and the result

**The question.** The Central Bank of The Bahamas launched the Sand Dollar in
October 2020. Theory expects a digital currency that competes with bank
deposits to push banks to pay more for them. The thesis (Nunes 2024) asked
whether Bahamian deposit rates rose after the launch
([background](docs/background.md)).

**The method.** A synthetic control is a weighted average of comparison
countries (donors) chosen so that it tracks the Bahamas before the launch;
after the launch it stands in for the Bahamas without the Sand Dollar, and the
gap between the two is the estimate. Here each country's deposit rate is
measured against its own 2010-2020 mean, and the weights on the thesis's 15
donors are the ones that best match the Bahamas' rate year by year over
2010-2020 (the outcome-only demeaned synthetic control). Placebo tests repeat
the exercise with each donor as if it had launched a digital currency, to see
how unusual the Bahamas' gap is ([methodology](docs/methodology.md)).

**The result.** In 2023 the gap between the Bahamian deposit rate and its
synthetic control was −1.0235 percentage points (pp): the synthetic rose with
the 2022-23 rate cycle while the Bahamian rate stayed flat. In the placebo test the
Bahamas comes in at rank 2 of 16, behind Saint Vincent and the Grenadines:
p = 0.125, with N = 16 units and a floor 1/16 = 0.0625, the smallest p the test
can give. Two caveats decide how to read the gap:

- **The donors.** Nine of the 15 donors launched digital currencies of their
  own during 2021-23 (DCash in the eight Eastern Caribbean Currency Union
  (ECCU) members, JAM-DEX in Jamaica), which the thesis's own donor criterion
  rules out. They carry 52% of the synthetic's weight. Without them the 2023
  gap shrinks to −0.4384 pp and the Bahamas ranks 4 of 7 (p = 0.571, N = 7,
  floor 0.143). The change in the gap comes from Jamaica: the fit without all nine is
  exactly the fit without Jamaica alone (gap −0.4384 pp), while dropping only
  the eight DCash donors gives −1.1483 pp (rank 1 of 8, at the floor 0.125).
- **Monetary policy.** The Bahamian dollar is pegged 1:1 to the US dollar,
  while 58% of the synthetic's weight sits on donors without a hard US-dollar
  peg (Jamaica, Trinidad and Tobago, the Dominican Republic, Fiji, Mauritius),
  several of which raised rates in 2022-23. With dollar-peg donors only, the
  gap disappears (+0.1229 pp, rank 10 of 11), though this pool fits the
  pre-period six times worse (MSPE 0.0491 against 0.0079, where the MSPE is
  the mean squared gap over 2010-2020 and lower is closer), which is why the
  thesis rejected it (footnote 26).

So the gap is not robust to removing donors that launched their own digital
currencies or lack a hard US-dollar peg, and there is no reliable
evidence that the Sand Dollar moved deposit rates. This is in line with the
thesis's defence, which concluded: "In the short-term there is no significant
indication that the Sand Dollar had any noticeable impact on bank deposits in
The Bahamas" (slide 8).

## What happened next (2024)

The panel is rebuilt from current IMF and World Bank data
([data](docs/data.md)). On the rebuilt 2010-2020 data the fit gives the same
weights as on the thesis data, so they are held fixed and the gap is extended:

| Year | Bahamas | Synthetic | Gap (pp) | Fewest monthly observations behind a value |
|---|---|---|---|---|
| 2021 | −0.9968 | −1.1647 | +0.1679 | 12 |
| 2022 | −1.0013 | −0.6329 | −0.3684 | 3 (Trinidad and Tobago) |
| 2023 | −0.9804 | +0.0430 | −1.0235 | 12 |
| 2024 | −0.9761 | +0.2146 | −1.1907 | 11 (Trinidad and Tobago) |

Demeaned rates; source [`results/update/gaps.csv`](results/update/gaps.csv).
The 2024 gap of −1.1907 pp rests on 11 months of Trinidad and Tobago data.
Its deposit rate is 1.50 in every year since 2011; the year is flagged all the
same.

- **Inference on a balanced pool.** Barbados has no deposit rate after 2022,
  so the 2024 placebo test uses the 15 units with data in every year 2010-2024
  and refits every placebo. The Bahamas ranks 1 of 15: p = 0.0667, which is the
  floor 1/15. That is an effect of the pool, not new evidence. On the frozen
  thesis data, dropping Barbados alone already moves the Bahamas from rank 2 of
  16 to 1 of 15, because Saint Vincent and the Grenadines' refitted placebo
  falls below it ([`placebo_2024.csv`](results/update/placebo_2024.csv)).
- **2025, as a refit sensitivity only.** Fixed weights cannot reach 2025:
  the Dominican Republic and Fiji (together 0.1155 of the weight) have no 2025
  value. Refitting on the 12 donors with data through 2025 gives a 2025 gap of
  −0.6494 pp, but Trinidad and Tobago then takes 0.3879 of the weight and its
  2025 value averages two months. Without it (11 donors) the 2025 gap is
  −0.4551 pp ([`refit_2025.csv`](results/update/refit_2025.csv)). On the
  balanced 13-unit pool the Bahamas ranks 1 of 13 (p = 0.0769, the floor
  1/13); the frozen thesis data on the same 13 units give rank 2 of 13
  (p = 0.154, floor 0.0769). That first place depends on the pool: without
  Trinidad and Tobago the Bahamas ranks 4 of 12 (p = 0.333, floor 0.0833)
  ([`placebo_2025.csv`](results/update/placebo_2025.csv)).

## Replication notes, in brief

- **The published predictors were identically zero, so the published weights
  reflect rounding.** Each thesis predictor is a country's series minus its
  own 2010-2020 mean, entered as its 2010-2020 mean: zero in exact arithmetic
  (the largest is 8.4e-15). Synth rescales each predictor by its spread across
  countries, which turns the rounding residue into numbers of order one, and
  the fit then weights them as if they were data. This repository reproduces
  every published digit in R and verifies it in Python, and labels the result
  "As published (2024): numerically degenerate specification".
<!-- fragility -->
- **Tiny changes move the published result.** The same R code fed inputs that
  differ by about 1e-15 gives a pre-period MSPE of 0.0179 instead of 0.0107;
  R reaches a lower MSPE (0.0097) at another choice of the predictor weights
  V, so the published optimum is not a minimum; and across optimizers and fit
  windows the 2023 gap runs from −0.04 to −1.22.
<!-- /fragility -->
- **The corrected estimate.** Matching the demeaned deposit rate itself is a
  convex problem with one optimal fit; its weights are certified unique and two
  independent R solvers agree. Its 2023 gap is −1.0235 pp, against −1.0822 pp
  as published.
- **The donor-pool caveat.** Nine donors ran digital currencies during the
  post-period, against the thesis's own criterion, and the gap shrinks or
  vanishes without them or with US-dollar-peg donors only (table below).
- **What survives from the thesis:** the sign and rough size of the gap under
  the corrected estimator on the thesis pool (−1.0822 published, −1.0235
  corrected); leave-one-out (all 7 corrected gaps are negative, where 2 of 7
  published ones were positive); and the conclusion of no clear effect:
  p = 0.125 with all donors (N = 16, floor 0.0625) and without the DCash
  donors (N = 8, at its floor 0.125); 0.571 without the DCash and JAM-DEX
  donors (N = 7, floor 0.143). **What does not:** that the Bahamas had "the
  most pronounced" placebo gap (Saint Vincent and the Grenadines ranks above
  it), and robustness to the choice of donors.
- `reproduction/r/thesis_as_published.R` is a 2026 reconstruction of the
  specification the thesis reports, validated digit by digit; no 2024 file
  contains it.

Evidence and details: [`docs/replication-notes.md`](docs/replication-notes.md).

## Robustness at a glance

Every donor pool gets its own fit and its own placebo test
([`donor_pools.csv`](results/thesis-corrected/donor_pools.csv)):

| Donor pool | Donors | Pre-period MSPE | 2023 gap (pp) | Placebo rank | p | p floor |
|---|---|---|---|---|---|---|
| Thesis pool (all 15 donors) | 15 | 0.0079 | −1.0235 | 2 of 16 | 0.125 | 0.0625 |
| Without DCash (ECCU) donors | 7 | 0.0089 | −1.1483 | 1 of 8 | 0.125 | 0.125 |
| Without DCash and JAM-DEX donors | 6 | 0.0173 | −0.4384 | 4 of 7 | 0.571 | 0.143 |
| USD-peg donors only (Barbados, Belize, ECCU) | 10 | 0.0491 | +0.1229 | 10 of 11 | 0.909 | 0.0909 |
| USD-peg donors and Trinidad and Tobago | 11 | 0.0302 | −0.2287 | 8 of 12 | 0.667 | 0.0833 |

- **Leave-one-out.** Dropping each of the 7 donors with positive weight in
  turn, the 2023 gap stays negative, from −0.4384 pp (without Jamaica) to
  −1.1609 pp (without Saint Kitts and Nevis)
  ([`loo.csv`](results/thesis-corrected/loo.csv)).
- **Fit window.** Fits that start in any year from 2010 to 2016, each demeaned
  over its own years, give 2023 gaps from −0.9486 pp (from 2016) to
  −1.6705 pp (from 2014) ([`windows.csv`](results/robustness/windows.csv)).
- **ADH with covariates in levels.** ADH (Abadie, Diamond and Hainmueller's
  synthetic control with covariates), run on the thesis's nine covariates in
  levels under two explicit rules for the CSV's missing values (rules A and B,
  defined in the
  [methodology](docs/methodology.md#robustness-adh-with-covariates-in-levels))
  and with two optimizers, gives 2023 gaps from −0.1534 to +0.3366 pp, with
  pre-period MSPEs of 0.0227 to 0.0687. The outcome-only fit on the same
  donors gives −0.6930 pp (rule A, 12 donors) and −1.0235 pp (rule B, 13
  donors) ([`adh_levels.csv`](results/robustness/adh_levels.csv)).
- **Cross-validation.** Fitted on 2010-2015 and judged on 2016-2020, the
  outcome-only fit has a validation MSPE of 0.0669 (all 15 donors) or 0.0884
  (the rule A and B donors), against 0.2706 to 0.4414 for ADH with covariates
  in levels ([`cross_validation.csv`](results/robustness/cross_validation.csv)).
- **No demeaning.** A plain synthetic control on the deposit rates in levels
  gives a 2023 gap of +0.0057 pp, but its pre-period MSPE is 0.1402, 18 times
  the lead's. In levels the Bahamas is among the lowest-rate units (only
  Barbados is lower from 2017), and its rate falls from 3.44% to 0.45% over
  2010-2020, a path no weighted average of the donors' levels follows. The
  thesis demeaned to bring it inside the donors' convex hull (p. 17)
  ([`demeaning_variants.csv`](results/robustness/demeaning_variants.csv)).

**In-time placebo.** Pretending the launch happened in 2016, with the fit on
2010-2015, produces fake gaps of up to 0.46 pp in absolute value before 2021;
pretending it happened in 2017 produces up to 0.66 pp. The real 2023 gap,
−1.02 pp, is larger, but only about one and a half times the largest fake gap
([`in_time.csv`](results/thesis-corrected/in_time.csv)).

## Why it might look like this

None of these is tested here; they are the candidate explanations from the
thesis, its defence and the data.

- **Sticky deposit rates in a concentrated banking sector.** The thesis
  argues that, as in many countries, a few dominant banks set deposit rates
  and adjust them sluggishly (thesis pp. 24-25, citing Neumark & Sharpe 1992,
  Hannan & Berger 1991 and Driscoll & Judson 2013).
- **Excess liquidity.** Bahamian banks hold excess liquidity, have few places
  to invest it and do not borrow from the central bank, so they have no need
  to compete for deposits (defence, slide 7; described here, since no
  machine-readable source for its charts is used).
- **Low adoption.** The Sand Dollar was about 0.2% of the currency in
  circulation in early 2023 (thesis p. 10) and about 0.43% in March 2026 (CBOB,
  Quarterly Statistical Digest, May 2026, Table 1.2).
- **Design.** It pays no interest and has holding limits, which makes it a
  means of payment rather than a store of value that competes with deposits
  (defence, slide 8; Fernández-Villaverde et al. 2021; Meller & Soons 2023).
- **The donors' tightening.** Several donors raised rates in 2022-23 while the
  Bahamas, with its dollar peg and flat deposit rate, did not. Jamaica's
  deposit rate went from 2.46% in 2020 to 6.23% in 2024 (5.16% in 2025), and
  Jamaica has 0.25 of the synthetic's weight; since 2020 the Bahamian rate has
  stayed between 0.45% and 0.59% ([`panel.csv`](data/processed/panel.csv)).

## Limitations and the identifying assumption

- **Identifying assumption** (Ferman & Pinto 2021): after demeaning, no shock
  after 2020 affects the Bahamas differently from its synthetic. The 2022-23
  rate cycle is a plausible violation, because the synthetic leans on donors
  without a hard US-dollar peg.
- **Launch timing.** The Sand Dollar launched in October 2020, but, as in the
  thesis, 2021 is the first post-launch year: the 2020 annual value, which
  includes October to December, is in the fit and in each unit's 2010-2020
  mean. This assumes the launch did not move the 2020 annual deposit rate.
  Fitting and demeaning over 2010-2019 instead, with 2020 left out, gives a
  2023 gap of −0.9535 pp and rank 3 of 16 (p = 0.1875, floor 0.0625), against
  −1.0235 pp and rank 2 with 2020 in
  ([`launch_timing.csv`](results/robustness/launch_timing.csv)).
- **Low power.** With 16 units the smallest possible p is 0.0625; in the
  pools without the digital-currency donors it rises to 0.125-0.143. Every p
  in this repository is printed with its N and floor.
- **One treated unit, annual data, a short post-period.** Three years on the
  thesis data and four in the update, with the deposit rate as the only
  outcome the data allow.
- **Partial years.** Some annual values average fewer than 12 months
  (Trinidad and Tobago in 2022, 2024 and 2025; Barbados in 2023 on the thesis
  data). The tables in `results/update` say so; the thesis-data tables do not
  record monthly coverage ([data](docs/data.md#partial-years)).
- **Data revisions.** The current IMF and World Bank series revise some thesis
  values, and broad money to GDP cannot be reproduced from the current WDI (41
  of 177 values match). The reported covariates-in-levels row uses the thesis
  CSV, so this would matter only for such a fit on the rebuilt panel
  ([bridge check](docs/data.md#the-bridge-check)).
- **R reproduction.** The as-published record reproduces bit for bit on the
  machine that made it (macOS on Apple silicon, R 4.3.3, reference BLAS) and
  on a fresh GitHub Actions macOS 15 runner (Apple silicon) that restores the
  library from `renv.lock`. It has not been tried on Linux, Windows or Intel
  Macs ([`reproduction/r/`](reproduction/r/README.md)).

## Reproduce

Python 3.12 with [uv](https://docs.astral.sh/uv/):

```sh
uv sync --frozen
make all        # regenerate every result into a temporary directory, compare
                # it with the committed results, and run the tests
make reproduce  # rewrite results/ from the committed data
make fetch      # pull current IMF and World Bank data into data/raw/<date>/
make update     # rebuild the panel and the update from data/raw/CURRENT
```

Of the Python targets only `make fetch` downloads data; `uv` itself downloads
packages until `uv sync --frozen` has run once. The R targets need a one-time
`make r-restore`, which also downloads packages. The R targets (`make r-record`,
`make r-robustness`, `make crosscheck-r`) rebuild the R fixtures inside pinned
renv libraries and run only on macOS on Apple silicon; see
[`reproduction/r/README.md`](reproduction/r/README.md).

To run the privacy check (no local paths or e-mail addresses) before every
commit, enable the repository's hook once: `git config core.hooksPath .githooks`.

## Repo map

| Path | Contents |
|---|---|
| [`analysis/`](analysis/) | the five analysis scripts, 01 (as published) to 05 (robustness) |
| [`src/cbdc_scm/`](src/cbdc_scm/) | the estimators, inference, the Synth port, data clients and plotting |
| [`reproduction/r/`](reproduction/r/) | the R record of the published runs, robustness runs and cross-checks |
| [`data/`](data/) | the frozen thesis panel, the raw API snapshot, the rebuilt panel, test datasets |
| [`results/`](results/) | every table and figure: `thesis-as-published/`, `thesis-corrected/`, `update/`, `robustness/` |
| [`tests/`](tests/) | the test suite and the R fixtures it checks against |
| [`docs/`](docs/) | [methodology](docs/methodology.md), [replication notes](docs/replication-notes.md), [data](docs/data.md), [background](docs/background.md), the [thesis](docs/thesis.pdf) and the [defence slides](docs/defense-slides.pdf) |

## Citation

Please cite the thesis, and this repository if you use its code.
[`CITATION.cff`](CITATION.cff) holds both (GitHub's "Cite this repository"
reads it). Every release is archived on Zenodo under
[doi:10.5281/zenodo.24796719](https://doi.org/10.5281/zenodo.24796719), which
resolves to the latest version.

> Nunes, T. (2024). *On Central Bank Digital Currencies: What Can We Learn from
> the Recent Experience of The Bahamas?* Master's thesis, Nova School of
> Business and Economics.

## Acknowledgements

The thesis was supervised by Miguel Lebre de Freitas and André Nunes at Nova
School of Business and Economics. As stated in the thesis, it used
infrastructure and resources funded by Fundação para a Ciência e a Tecnologia
(UID/ECO/00124/2013, UID/ECO/00124/2019 and Social Sciences DataLab, Project
22209), POR Lisboa (LISBOA-01-0145-FEDER-007722 and Social Sciences DataLab,
Project 22209) and POR Norte (Social Sciences DataLab, Project 22209).

## Licences

- **Code:** GPL-2.0-only ([`LICENSE`](LICENSE)). The Synth port translates
  GPL code from R 4.3.3 (The R Core Team, the R Foundation, Robert Gentleman
  and Ross Ihaka), Synth 1.1-8 (Jens Hainmueller and Alexis Diamond), kernlab
  0.9-32 (Alexandros Karatzoglou) and optimx 2023-10.21 (John C. Nash and Ravi
  Varadhan). Each ported file names its source files and their copyright
  holders.
- **Documentation and figures:** CC BY 4.0 ([`LICENSE-docs`](LICENSE-docs)),
  except the thesis and slides PDFs, which are the author's and are included
  for reference.
- **Data:** each dataset keeps its own terms, with the IMF and World Bank
  attributions, in [`data/NOTICE.md`](data/NOTICE.md).
