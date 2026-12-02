# Methodology

This page defines the estimators, the inference and the checks behind every
number in [`results/`](../results/). Why the thesis's own specification is not
the lead is explained in [the replication notes](replication-notes.md).

**Setting.** The treated unit is the Bahamas (`BS`); the Sand Dollar launched
in October 2020. The donors are the thesis's 15 countries: the eight members of
the Eastern Caribbean Currency Union (Antigua and Barbuda, Dominica, Grenada,
Saint Kitts and Nevis, Saint Vincent and the Grenadines, Saint Lucia,
Montserrat, Anguilla), Barbados, Belize, Trinidad and Tobago, Jamaica, Fiji,
Mauritius and the Dominican Republic. The outcome is the annual deposit rate
(IMF `MFS_IR`). The fit period is 2010-2020 and the post-period 2021-2023 on
the thesis data, 2021-2024 in the update. As in the thesis, 2021 is the first
post-launch year, so the 2020 annual value, three months of which follow the
launch, is in the fit: this assumes the launch did not move it. Fitting and
demeaning over 2010-2019 instead, with 2020 in neither window, gives a 2023 gap
of −0.9535 pp and placebo rank 3 of 16 (p = 0.1875, floor 0.0625;
[`launch_timing.csv`](../results/robustness/launch_timing.csv)).

## The lead estimator: outcome-only demeaned synthetic control

With `Y` the deposit rate minus each unit's own 2010-2020 mean, the weights
solve

```
w* = argmin over the simplex of  sum over t = 2010..2020 of (Y_1t - sum_j w_j Y_jt)^2
```

where the simplex means `w_j >= 0` and `sum_j w_j = 1`. The synthetic Bahamas
is `sum_j w*_j Y_jt`, and the gap is the Bahamas minus its synthetic. After
2020 every unit is demeaned by the same 2010-2020 constant, so no post-period
data enter the fit.

- **Where it sits in the literature.** It is the special case of the ADH
  framework (Abadie & Gardeazabal 2003; Abadie, Diamond & Hainmueller 2010,
  2015) in which the pre-treatment outcomes are the only predictors. Kaul,
  Klößner, Pfeifer & Schieler (2022) show that this makes covariates
  irrelevant, and warn that it can bias estimates when covariates do predict
  the outcome.
- **Demeaning.** Demeaning by the pre-treatment mean is the demeaned synthetic
  control of Ferman & Pinto (2021). With weights that sum to one it is
  equivalent to a synthetic control with an unrestricted intercept
  (Doudchenko & Imbens 2016) and to augsynth's `fixedeff = TRUE` (Ben-Michael,
  Feller & Rothstein 2021). It is the demeaning the thesis itself used.
- **Why it leads.** The thesis's covariates carried no information (they are
  zero up to rounding, see [the replication notes](replication-notes.md)), so
  the published specification was already covariate-free in effect. This
  problem is a convex quadratic program with one optimal fit; the main fit's
  weights are certified unique and independent solvers agree. In a held-out
  comparison (train 2010-2015, validate 2016-2020) it predicts the validation
  years better than ADH with the covariates in levels
  ([cross-validation](#robustness-adh-with-covariates-in-levels)). Its
  in-sample fit cannot be the argument: outcome-only has the lowest pre-period
  MSPE by construction.
- **Identifying assumption** (Ferman & Pinto 2021): after demeaning, no
  time-varying shock after 2020 affects the Bahamas differently from its
  synthetic. The main threat is the 2022-23 rate cycle: the Bahamas pegs its
  dollar 1:1 to the US dollar and its deposit rate stayed flat, while 58% of
  the synthetic's weight sits on donors without a hard US-dollar peg (Jamaica,
  Trinidad and Tobago, the Dominican Republic, Fiji, Mauritius).

### Solver and certificates

[`src/cbdc_scm/scm/simplex.py`](../src/cbdc_scm/scm/simplex.py) solves the
problem exactly: a non-negative least-squares start and a primal active-set
method. Each fit returns a KKT certificate
(stationarity, complementarity and feasibility residuals). The residuals are
absolute, so they scale with the outcome squared; on the thesis fits each is
at most 1e-10.

Every outcome-only fit runs the uniqueness check;
[`certificates.csv`](../results/thesis-corrected/certificates.csv) records the
main, 2014-window, leave-one-out and placebo fits:

1. The weights are certified unique when `[Z0_S; 1']` (the active donors'
   fit-period outcomes, with a row of ones) has full column rank and
   complementarity is strict: every zero weight's multiplier exceeds 1e-10
   times the problem's scale (the largest absolute entry of `Z0'Z0` and
   `Z0'Z1`, or 1 if that is smaller).
2. Otherwise, `2J` linear programs find the smallest and largest value of each
   weight over the optimal set, `|Z0 w - Z0 w*|_inf <= 1e-9`; a range no wider
   than 1e-7 counts as collapsed.
3. If the weights are not unique, the gap is reported as a per-year interval
   over the optimal set (Abadie & L'Hour 2021).

Every fit on the thesis data (main, 2014 window, leave-one-out, placebos) is
certified unique. A fit with pre-period RMSPE at most 1e-6 interpolates the
treated unit; it is flagged and left out of ratio-based p-values rather than
divided by a number close to zero.

## Inference

- **Placebos in space** (Abadie, Diamond & Hainmueller 2010). Each donor in
  turn is treated as if it had launched a CBDC, with the Bahamas moved into its
  donor pool, and refitted. The statistic is the ratio of post-period to
  pre-period RMSPE. The Bahamas' p is its rank divided by the number of units
  N. With N units the smallest possible p is 1/N (the floor), and every table
  prints N and the floor next to p. A p at its floor is the most extreme value
  the test can give, nothing more. The optional variant that drops placebos
  with a pre-period MSPE above five times the Bahamas' is not reported.
- **Leave-one-out** (Abadie, Diamond & Hainmueller 2015). The fit is repeated
  without each donor that has positive weight.
- **In-time placebo.** A fake treatment in 2016 (and in 2017, as a check):
  fitted and demeaned over 2010 to the year before, with the fake post-period
  ending in 2020. The fake gap path and its largest absolute value are reported
  next to the real gaps. There is no RMSPE ratio: with at most seven fit years
  and 15 donors the fit can come close to interpolating.
- **Fit windows.** Fits that start in each year from 2010 to 2016 and end in
  2020, each demeaned over its own years
  ([`windows.csv`](../results/robustness/windows.csv)); the thesis's own
  robustness window is 2014-2020.
- **Demeaning variants.** Demeaned over the fit window (the lead) and not
  demeaned at all (plain synthetic control in levels,
  [`demeaning_variants.csv`](../results/robustness/demeaning_variants.csv)).
  Demeaning over the full sample, 2010-2023, is invalid because it uses
  post-treatment years; it appears only in the replication notes.
- **Donor pools.** Always reported: the thesis pool, without the DCash donors
  (the eight ECCU members), without the DCash and JAM-DEX donors (also
  Jamaica), US-dollar-peg donors only (Barbados, Belize and the ECCU), and the
  peg donors plus Trinidad and Tobago. Each pool gets its own fit and its own
  placebo test ([`donor_pools.csv`](../results/thesis-corrected/donor_pools.csv)).

## The update

The update ([`analysis/04_update.py`](../analysis/04_update.py)) runs on the
panel rebuilt from current IMF and World Bank data ([data](data.md)).

- **Revisions test.** The outcome-only fit on the rebuilt 2010-2020 data gives
  the thesis weights to within 4e-14.
- **Fixed-weight extension.** The 2010-2020 weights are held fixed and the gap
  is extended to 2024. Every year in a gap table carries `n_months`, the fewest
  monthly observations behind the Bahamas' value or a positive-weight donor's,
  and `partial`, the values with fewer than 12.
- **2025 is a refit sensitivity, not an extension.** The Dominican Republic and
  Fiji (together 0.1155 of the weight) have no 2025 value, so fixed weights
  cannot reach 2025. The weights are refitted on the 12 donors with data in
  every year 2010-2025, with and without Trinidad and Tobago, whose 2025 value
  averages two months. Every 2025 table is labelled "2025 refit sensitivity:
  weights refitted, not held fixed".
- **Balanced-pool inference.** Placebo tests need every unit in every year, so
  the update uses the units with deposit data from 2010 to the end year, and
  refits every placebo: 15 units through 2024 (Barbados dropped as donor and
  placebo; it has weight in 8 of the 15 thesis placebo fits) and 13 through
  2025 (the Dominican Republic and Fiji dropped too). Each table shows the
  frozen thesis result next to it, and the frozen data restricted to the
  balanced pool's units, which isolates the pool effect: a change in p caused
  by dropping units says nothing about the Sand Dollar.

## Robustness: ADH with covariates in levels

The thesis's nine covariates are used in levels, as ADH intend, with Synth's
nested search over the predictor weights V. Any number that needs that search
comes from R (`make r-robustness`, both `optimx "All"` and Synth's default
optimizer) and is verified in Python by Synth's inner problem at R's V
([`adh_levels.csv`](../results/robustness/adh_levels.csv), `max_dw_at_r_v`).

In levels the 0.0 placeholders matter. They become missing values, after which
Montserrat and Anguilla have no T-bill or broad-money data and the Dominican
Republic no T-bill rate. Two explicit rules handle that:

- **Rule A:** all 9 covariates, without Montserrat, Anguilla and the Dominican
  Republic (12 donors);
- **Rule B:** 7 covariates (no T-bill rate, no bank premium), without
  Montserrat and Anguilla (13 donors).

Each rule is reported next to the outcome-only fit on the same donors, which
separates the effect of the method from that of the smaller pool. The run that
keeps the placeholders as data is reported once, labelled invalid.

**Cross-validation** ([`cross_validation.csv`](../results/robustness/cross_validation.csv)):
train on 2010-2015 and validate on 2016-2020, with the outcome demeaned over
the training years and the covariates, in levels, averaged over them, in the
spirit of Abadie, Diamond & Hainmueller (2015).

**Theory check** ([`theory.csv`](../results/robustness/theory.csv)): R Synth
with the 11 demeaned pre-period outcomes as its only predictors and `optimx
"All"` should land on the outcome-only optimum. It does, within a relative
MSPE gap of 1e-3 and a largest weight difference of 1e-2, so the row is a test
of that equivalence rather than an illustration.

## The as-published record and the Python port

The thesis's numbers come from R: Synth 1.1-8 with `optimx "All"`, which runs
a battery of optimizers over V from two starting points. Replaying that search
bit for bit in Python is impractical (it would mean reproducing R's BLAS
operation order and `nlminb`), so the published numbers are produced in R
under a pinned library ([`reproduction/r/`](../reproduction/r/README.md)) and
stored as hex-float fixtures. Python never reports a nested-V estimate of its
own. `thesis_as_published.R` is a 2026 reconstruction of the specification the
thesis reports, validated by reproducing every published digit; it is not the
original 2024 code.

`src/cbdc_scm/scm/synth_r/` is a faithful port of every deterministic step of R
Synth 1.1-8: the CSV parse, `dataprep`, predictor scaling, the
`kernlab::ipop` inner solve, and W, loss and gaps at a given V. At R's V it
matches all 26 thesis runs, with W within 1.7e-14 and gaps within 5.1e-14
([`verification.csv`](../results/thesis-as-published/verification.csv)). Its
port of Synth's default search (Nelder-Mead and BFGS) exists only to test the
port.

**Canonical cases.** The port and the outcome-only estimator are also run on
Basque, Prop 99 and West Germany. R Synth's default does not reproduce ADH
2010's published Prop 99 weights: it gives Utah .343, Nevada .236, Montana
.182, Colorado .175 and Connecticut .062, against the published .334, .234,
.199, .164 and .069. The published weights came from a different
implementation, so the tests compare with R's own results and check the
published weights only loosely (the same five donors, each within 0.02).

**Independent cross-checks** ([`reproduction/r/crosscheck/`](../reproduction/r/crosscheck/README.md)):

- R `quadprog` on the same problem (with a ridge of 1e-12 times the mean of
  the Gram matrix's diagonal, because each unit's demeaned outcomes sum to zero
  and make that matrix singular) agrees with the Python weights to within
  1e-9 on the main fit, the 15 placebos, the 2014 window and the three
  canonical cases, and with the fitted paths to within 1e-9 on the thesis
  fits;
- augsynth (`progfunc = "None"`, `fixedeff = TRUE`), pinned at commit
  `7a90ea4`, the last before it required `osqp >= 1.0.0`, agrees to within
  1e-5 (it solves with OSQP at a tolerance of 1e-8).

## Numerical conventions

- Fixtures store inputs and outputs as hex floats (R `sprintf("%a")`, Python
  `float.hex`), never decimal JSON, and `tests/fixtures/SHA256SUMS` lists them.
- Each results table is written twice: `<name>.csv` at full precision and
  `<name>_display.csv` rounded to 4 decimal places.
- `make check-results` regenerates every result into a temporary directory and
  compares the numeric tables with the committed ones within a relative
  tolerance of 1e-9 and an absolute one of 1e-12 (Accelerate on macOS and
  OpenBLAS on Linux differ in the last bits). In the display tables the
  numbers must agree within one unit of the fourth decimal, since that noise
  can flip a last digit near a rounding tie, and the text must match exactly;
  a value that rounds to zero prints as `0.0000`, never `-0.0000`.
- No analysis or test touches the network; only `make fetch` does.
