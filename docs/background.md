# Background

## The Sand Dollar

The Central Bank of The Bahamas (CBOB) launched the Sand Dollar, a retail
central bank digital currency (CBDC), in October 2020. When the thesis was
written it was the oldest CBDC still in operation and widely available to the
public (thesis p. 3).

- **Design.** Wallets come in two tiers: without identity checks, a holding
  limit of $500 and transactions of up to $1,500 a month; with them, a holding
  limit of $8,000 and transactions of up to $10,000, in Bahamian dollars
  (thesis p. 10), which have been pegged 1:1 to the US dollar since 1966
  (footnote 26, p. 21). The Sand Dollar pays no interest. Holding limits are
  meant to stop deposits from draining out of banks.
- **Adoption** has stayed low: 0.2% of the Bahamian currency in circulation in
  the first quarter of 2023 (thesis p. 10, from CBOB data), and about 0.43% in
  March 2026 (CBOB, Quarterly Statistical Digest, May 2026, Table 1.2).
- **Context.** The country is spread over some 700 islands, and financial
  inclusion is one of the CBOB's priorities (thesis p. 11).

**Other CBDCs nearby.** The Eastern Caribbean Central Bank ran DCash for its
eight currency-union members: a pilot from March 2021, an outage from January
to March 2022, and an end in 2024. Jamaica's JAM-DEX became legal tender in
2022. Nigeria launched the eNaira in October 2021. Nine of the thesis's 15
donors are DCash or JAM-DEX economies, which matters for the estimate (see
[the replication notes](replication-notes.md#3-the-donor-pool-and-its-sensitivity)).

## The thesis

*On Central Bank Digital Currencies: What Can We Learn from the Recent
Experience of The Bahamas?* is a Work Project for the Master's in Economics at
Nova School of Business and Economics, submitted on 17 May 2024 and supervised
by Miguel Lebre de Freitas and André Nunes ([PDF](thesis.pdf);
[defence slides](defense-slides.pdf), June 2024).

- **Question.** The literature expects a CBDC that competes with bank deposits
  to push banks to pay more for them, because deposits are cheaper funding than
  borrowing from the central bank (thesis p. 9). The thesis tested whether the
  Sand Dollar raised deposit rates in the Bahamas (p. 11). The defence framed
  the theoretical prediction as an increase or no effect (slide 6).
- **Method.** A synthetic control (Abadie, Diamond & Hainmueller 2010) with R's
  Synth package: the Bahamas against a weighted average of 15 Caribbean and
  other small open economies, on annual IMF data for 2010-2023, with every
  variable demeaned by its country's 2010-2020 mean. The published fit used nine
  predictors: inflation; the lending, savings and T-bill rates; the
  lending-deposit spread; the bank premium (lending minus T-bill rate); and
  broad-money growth, broad money to GDP and to reserves.
- **Finding.** After 2020 the Bahamian deposit rate fell relative to its
  synthetic control, the opposite of the hypothesis. The Bahamian rate itself
  stayed nearly flat below 1% a year; the synthetic rose. The thesis pointed to
  the Sand Dollar's low adoption and to sticky deposit rates in concentrated
  banking sectors (Neumark & Sharpe 1992; Hannan & Berger 1991; Driscoll &
  Judson 2013), and called for data on banks' funding and deposit volumes.
- **The defence added evidence** from CBOB banking statistics (slide 7): banks
  do not borrow from the central bank; they hold excess liquidity and have
  few places to invest it; residents' deposits have been rising and
  non-residents' falling; and Sand Dollar use, though low, was roughly doubling
  each year. No machine-readable source for those charts is used here, so they
  are described, not redrawn. Slide 8 placed the Sand Dollar in a design space:
  without interest and with holding limits it is a means of payment, not a
  store of value, which is the kind of CBDC that Fernández-Villaverde,
  Sanches, Schilling & Uhlig (2021) and Meller & Soons (2023) expect not to
  draw deposits away from banks.

## How the specification evolved

The published specification was the last of several attempts, recorded in the
thesis (pp. 10, 16-18 and footnote 26) and in the author's working notes from
2024.

- **Outcomes tried.** The deposit rate was the one outcome the data allowed.
  The T-bill rate, the money-market rate, the volume of deposits and monetary
  aggregates were all considered and dropped because the Bahamas or too many
  donors lacked complete series (p. 17). A deposit-volume analysis failed for
  want of base-money data, and broad money cannot show a move from bank
  deposits into Sand Dollar wallets, since it counts both (p. 18 and
  footnote 21).
- **Nigeria dropped.** Only the Bahamas and Nigeria had a CBDC open to the
  public with at least two years of data after launch. Nigeria's indicators,
  and those of its potential donors in the region, were too volatile before
  the launch to build a credible synthetic Nigeria (footnote 11; slide 5).
- **Frequency and windows.** Quarterly runs, starting in 1990, 2010, 2014 and
  2016, left too few donors and predictors with complete data. Annual fit
  windows starting in 2010, 2012, 2014 and 2016, and one ending in 2019, were
  compared before settling on 2010-2020, with 2014-2020 kept as the robustness
  window.
- **Predictors.** The thesis considered 13 indicators, including GDP growth,
  the policy rate and the exchange rate to the US dollar (p. 16). Early annual
  runs used six demeaned predictors (inflation, the lending, savings and T-bill
  rates, the spread and the bank premium); adding the three broad-money
  variables produced the published nine and the published weights. Because
  every demeaned predictor enters as a zero, such changes move the weights
  through rounding, not information ([replication notes](replication-notes.md#1-the-published-specification-is-degenerate)).
- **Demeaning.** The Bahamas has one of the lowest deposit rates in the pool.
  Demeaning removes each country's fixed level, so the Bahamas lies within
  the range of the donors (p. 17).
- **Footnote 26's four alternatives,** each rejected:
  1. adding years before 2010, which brought in the volatility of the 2008-09
     crisis in small island economies (Kouame & Reyes 2011);
  2. converting nominal rates to real ones with a moving average of
     inflation, which the pandemic's inflation spike made noisier;
  3. quarterly data, which too few countries report to the IMF for the
     indicators needed;
  4. a donor pool of fixed-exchange-rate countries only, whose pre-period fit
     was much worse.

  The fourth is rerun here as the "USD-peg donors only" row of the donor-pool
  table: its pre-period MSPE is 0.0491, against 0.0079 for the thesis pool,
  which agrees with the thesis, and its 2023 gap is +0.1229
  ([`donor_pools.csv`](../results/thesis-corrected/donor_pools.csv)).

## Where this leaves the thesis

The thesis expected the Sand Dollar to push Bahamian deposit rates up, and
nothing here shows that: the gap is negative on the thesis pool, and the
positive 2023 estimates in the robustness checks are small, at most
+0.3366 pp (ADH with covariates in levels,
[`adh_levels.csv`](../results/robustness/adh_levels.csv)). But the data cannot
settle the sign of an effect either. The thesis's estimate of a fall relative
to the synthetic control does not hold up as a Sand Dollar effect: the
published fit is numerically degenerate, and the corrected gap depends on
donors that ran their own CBDCs or lack a hard US-dollar peg. The details are
in [the replication notes](replication-notes.md), and the update to 2024 is in the
[README](../README.md#what-happened-next-2024).
