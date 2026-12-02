# Replication notes

The thesis (Nunes 2024, [PDF](thesis.pdf)) estimated the effect of the Sand
Dollar on Bahamian deposit rates with R's Synth package. This page sets out
what a full replication in 2026 found, with the evidence for each point. The
short version is in the [README](../README.md#replication-notes-in-brief); the
estimators and tests are defined in [the methodology](methodology.md).

Unless a paragraph says otherwise, every number below is read from a table
under [`results/`](../results/), which `make reproduce` regenerates. Tables and figures of the published fit carry the
label "As published (2024): numerically degenerate specification".

## 1. The published specification is degenerate

**The predictors are zero.** Every thesis predictor `X_DM` is the raw series
minus that country's 2010-2020 mean. The specification enters each predictor
as its 2010-2020 mean (`predictors.op = "mean"`), which is therefore zero in
exact arithmetic. What Synth receives is rounding residue: the largest
absolute value among the nine predictors is 8.4e-15
([`degeneracy.csv`](../results/thesis-as-published/degeneracy.csv)).

**Synth rescales the residue.** Synth divides each predictor row by its
standard deviation across units. That turns the residue into numbers of order
one, whose largest values per predictor lie between 2.16 and 2.97 after
scaling, and the nested search over the predictor weights V then fits them as
if they were data. The published V and W are set by floating-point rounding,
not by the economics of the predictors.

**Small changes move the result.** The table below runs the published
specification with one change at a time
([`fragility.csv`](../results/thesis-as-published/fragility.csv); the R runs
are in [`results/thesis-as-published/r/`](../results/thesis-as-published/r/)):

<!-- fragility -->
*As published (2024): numerically degenerate specification*

| Variant | What changes | Pre-period MSPE (loss V) | 2023 gap (pp) |
|---|---|---|---|
| `published` | none: the published fit, `optimx "All"` | 0.0107 | −1.0822 |
| `decimal_roundtrip` | the same R code, inputs round-tripped through decimal JSON (changes of about 1e-15) | 0.0179 | −0.8913 |
| `better_v` | `synth(custom.v = V*)` at another V | 0.0097 | −1.0246 |
| `default_optim` | Synth's default optimizer (Nelder-Mead, BFGS) | 0.0248 | −0.0425 |
| `window_2014` | fit window 2014-2020, `optimx "All"` | 0.0112 | −1.2182 |

- Inputs that differ by about 1e-15 give a loss of 0.0179 instead of 0.0107,
  with different weights.
- The published optimum is not a minimum: R's own evaluator reaches 0.00971
  at another V.
- Across optimizers and windows the 2023 gap runs from −0.04 to −1.22.
<!-- /fragility -->

**What can and cannot be reproduced.** Python cannot practically reproduce the
published numbers: that would mean replaying R's `optimx "All"` search bit for
bit, including R's BLAS operation order and `nlminb`. So the published runs
(main fit, leave-one-out, the 15 placebos and the default optimizer), with two
2014-2020 window variants, are recorded in R under a pinned library
([`reproduction/r/`](../reproduction/r/README.md)), and the record reproduces
every published digit, including the pre-period MSPE of 0.01069565 (thesis
p. 19). The Python port reproduces every deterministic step of Synth at R's V:
W within 1.7e-14 and gaps within 5.1e-14 on all 26 runs
([`verification.csv`](../results/thesis-as-published/verification.csv)).

Two of the thesis's figures are not reproduced, and neither prints a number:

- **The 2014-2020 window (thesis Figure 5).** Its plotted Bahamas series is
  demeaned over 2014-2020. The record holds two refits of the published
  specification over 2014-2020, and neither draws the figure's gaps, read off
  it as about −0.32 in 2014 and +0.37 in 2021:
  - `window_2014` fits the thesis CSV's columns, which are demeaned over
    2010-2020, so it is a variant of the published fit, not the thesis's own
    window run. Its gaps are −0.10 in 2014 and +0.72 in 2021
    ([`thesis_window_2014.json`](../results/thesis-as-published/r/thesis_window_2014.json)).
  - `window_2014_redemeaned` first re-demeans the outcome and the nine
    predictors over 2014-2020. It draws the figure's Bahamas series (+0.43 in
    2014, 0.00 in 2017) but not its synthetic: its gaps are −0.14 in 2014 and
    −0.22 in 2021
    ([`thesis_window_2014_redemeaned.json`](../results/thesis-as-published/r/thesis_window_2014_redemeaned.json)).
    Re-demeaned and averaged over the same years, its predictors are zero up
    to rounding, as in the published fit, so its V and W follow the rounding
    residue of the demeaning. The 2024 code that drew the figure is not in
    this repository (section 5), so that residue cannot be replayed.
- **The placebo plot (Appendix C).** It does not show the placebos with the
  largest gaps, such as the Dominican Republic's +3.74 in 2023
  ([`thesis_placebo_16.json`](../results/thesis-as-published/r/thesis_placebo_16.json)).
  The record holds all 15.

The published weights, for reference only. They are not robust: the same
specification gives different weights after changes of 1e-15.

| As published (2024): numerically degenerate specification | |
|---|---|
| Country weights (W) | Jamaica .2931, Saint Kitts and Nevis .2415, Belize .1334, Dominica .0880, Saint Vincent and the Grenadines .0877, Dominican Republic .0839, Fiji .0724, others 0 |
| Predictor weights (V) | T-bill rate .3131, savings rate .3115, inflation .3033, broad money to reserves .0323, bank premium .0209, broad money to GDP .0081, spread .0073, broad-money growth .0035, lending rate 0 |

## 2. The corrected estimator: outcome-only demeaned synthetic control

The lead estimate drops the degenerate covariates and matches the demeaned
deposit rate itself, year by year over 2010-2020 (definition and literature in
[the methodology](methodology.md#the-lead-estimator-outcome-only-demeaned-synthetic-control)).
The thesis's covariates carried no information, so the published fit was
already covariate-free in effect; the corrected problem has one optimal fit,
its weights are certified unique, and R's `quadprog` and augsynth agree with
it.

| | As published (2024): numerically degenerate specification | Outcome-only (lead) | ADH, covariates in levels (robustness) |
|---|---|---|---|
| Pre-period MSPE | 0.0107 | 0.0079 (lowest by construction) | 0.0227 to 0.0687, by missing-data rule and optimizer |
| 2023 gap (pp) | −1.0822 | −1.0235 | −0.1534 to +0.3366, by rule and optimizer |
| Placebo rank | 1 of 16: p = 0.0625, the floor 1/16 | 2 of 16 (Saint Vincent and the Grenadines 1st): p = 0.125, floor 0.0625 | not run |
| Leave-one-out 2023 gaps | 2 of 7 positive (+0.2141 without Jamaica, +0.2152 without Dominica) | all 7 negative (−0.4384 to −1.1609) | not run |
| Main donors | Jamaica .2931, Saint Kitts and Nevis .2415, Belize .1334, Dominica .0880, Saint Vincent .0877, Dominican Republic .0839, Fiji .0724 | Saint Kitts and Nevis .2679, Jamaica .2477, Trinidad and Tobago .1706, Belize .1539, Dominican Republic .0603, Fiji .0552, Mauritius .0443 | depends on the rule |

Sources: [`thesis-as-published/`](../results/thesis-as-published/),
[`thesis-corrected/`](../results/thesis-corrected/),
[`robustness/adh_levels.csv`](../results/robustness/adh_levels.csv) (the
invalid run that keeps the placeholders as data is left out of the range).

**Identifying assumption** (Ferman & Pinto 2021): after demeaning, no
time-varying shock after 2020 affects the Bahamas differently from its
synthetic. The main threat is the 2022-23 rate cycle. The Bahamas pegs 1:1 to
the US dollar and its deposit rate stayed flat amid excess liquidity, while
58% of the synthetic's weight sits on donors without a hard US-dollar peg
(Jamaica, Trinidad and Tobago, the Dominican Republic, Fiji, Mauritius),
several of which tightened.

**Demeaning over the full sample is invalid.** Demeaning by each country's
2010-2023 mean, instead of its 2010-2020 mean, lets the post-treatment years
set the level the fit is matched on. On the thesis data it shrinks the 2023
gap by 43%, from −1.0235 to about −0.59 (computed in `tests/test_docs.py`,
`test_full_sample_demeaning_figure`). It is shown here only as a warning and
appears in no results table.

## 3. The donor pool and its sensitivity

**The thesis's donor criterion.** Criterion (2) requires that the donors "did
not experience the introduction of a CBDC or similar events during the study
period" (thesis p. 17). Nine of the 15 donors did so inside the 2021-23
post-period:

- the eight members of the Eastern Caribbean Currency Union, through DCash
  (pilot from March 2021, an outage from January to March 2022, ended in 2024);
- Jamaica, through JAM-DEX (legal tender in 2022).

Uptake was tiny, as with the Sand Dollar, but the criterion was not met. These
donors carry 52% of the lead's weight and about 71% of the published weight.

**Monetary regime.** The second sensitivity is the identifying assumption
above. The thesis itself tried a pool of fixed-exchange-rate donors only
(footnote 26) and rejected it for its poor pre-period fit.

| Donor pool (outcome-only, thesis data) | Donors | Pre-period MSPE | 2023 gap (pp) | Placebo rank | p | p floor |
|---|---|---|---|---|---|---|
| Thesis pool (all 15 donors) | 15 | 0.0079 | −1.0235 | 2 of 16 | 0.125 | 0.0625 |
| Without DCash (ECCU) donors | 7 | 0.0089 | −1.1483 | 1 of 8 | 0.125 | 0.125 |
| Without DCash and JAM-DEX donors | 6 | 0.0173 | −0.4384 | 4 of 7 | 0.571 | 0.143 |
| USD-peg donors only (BB, BZ, ECCU) | 10 | 0.0491 | +0.1229 | 10 of 11 | 0.909 | 0.0909 |
| USD-peg donors and TT | 11 | 0.0302 | −0.2287 | 8 of 12 | 0.667 | 0.0833 |

Source: [`donor_pools.csv`](../results/thesis-corrected/donor_pools.csv).

**Reading.** The −1 pp gap depends on donors that ran their own CBDCs or lack
a hard US-dollar peg. Without them it shrinks or vanishes, and it cannot
be told apart from the placebos. The change comes from Jamaica: the fit
without all nine digital-currency donors is exactly the fit without Jamaica
alone (gap −0.4384 pp), while dropping only the eight DCash donors gives
−1.1483 pp (rank 1 of 8, at the floor 0.125, so with 8 units the test cannot
say more). This is consistent with the thesis's conclusion that the Sand
Dollar had no clear effect, and it undercuts any reading of the gap as a Sand
Dollar effect. The headline keeps the thesis pool, with this table beside it.

## 4. What survives from the thesis's claims

Survives:

- the sign and size of the gap (−1.0822 published, −1.0235 corrected), on the
  thesis pool;
- leave-one-out: all 7 corrected gaps are negative, against 2 of 7 positive in
  the published fit;
- the conclusion of "absence of a significant impact" (thesis p. 25): p = 0.125
  with all donors (N = 16, floor 0.0625) and without the DCash donors (N = 8,
  at its floor 0.125); 0.571 without the DCash and JAM-DEX donors (N = 7,
  floor 0.143).

Does not survive:

- that the Bahamas' placebo gap was "the most pronounced" (thesis p. 22): under
  the lead, Saint Vincent and the Grenadines ranks above it;
- that the results are robust to the composition of the donor pool (section 3);
- any reading of the published V as evidence about which predictors drive
  deposit rates: the predictors are zero (section 1).

## 5. Provenance of the published specification

- The last 2024 commit of the original repository (67b39f7, 27 May 2024) has
  an R script with 11 predictors that excludes Jamaica and Fiji, which carry
  .29 and .07 of the published weight.
- No committed 2024 file contains the specification the thesis reports.
- `reproduction/r/thesis_as_published.R` is therefore a 2026 reconstruction of
  that specification, validated by reproducing every published digit. It is
  not the original code. The 2024 working files are not included here.

How the specification came to be, from the outcomes tried to the alternatives
in footnote 26, is told in [the background](background.md#how-the-specification-evolved).

## 6. Placeholders in the thesis CSV

The frozen CSV stores `0.0`, not a missing value, for some 2010 values:

- Montserrat and Anguilla: the T-bill rate, the bank premium and the three
  broad-money variables;
- the Dominican Republic: the T-bill rate and the bank premium.

`BANK_PREM_RATE = 0` contradicts its own formula (lending rate minus T-bill
rate). The demeaned outcome-only estimate is unaffected. A specification with
covariates in levels is affected, which is why the ADH-levels row is reported
as a range across explicit missing-data rules
([methodology](methodology.md#robustness-adh-with-covariates-in-levels)).
