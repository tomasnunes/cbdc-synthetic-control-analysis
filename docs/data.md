# Data

Three kinds of data feed this repository: the frozen panel the thesis used, a
snapshot of the current IMF and World Bank series from which the panel is
rebuilt and extended, and three canonical test datasets. Their licences and
the required attributions are in [`data/NOTICE.md`](../data/NOTICE.md).

| Path | What it is | Written by |
|---|---|---|
| [`data/thesis-2024-05-15/`](../data/thesis-2024-05-15/) | the thesis's annual panel, frozen as it stood on 15 May 2024 | nothing (read-only) |
| [`data/raw/<date>/`](../data/raw/) | untouched IMF and World Bank API responses, with a manifest | `make fetch` |
| [`data/raw/CURRENT`](../data/raw/CURRENT) | the name of the snapshot in use (a plain text file) | `make fetch` |
| [`data/processed/panel.csv`](../data/processed/panel.csv) | the tidy annual panel 2010-2025 rebuilt from the snapshot | `analysis/03_build_panel.py` |
| [`data/third_party/`](../data/third_party/) | Basque, Prop 99 and West Germany, for testing the estimators | nothing (read-only) |

## The frozen thesis panel

`synthetic-control-dataset-bahamas-yearly.csv` has one row per country and
year, 2010-2023, for the Bahamas (`BS`) and the 15 donors, with each thesis
variable in levels and demeaned (`_DM`, the level minus the country's
2010-2020 mean). Its sha256 is
`08e6f26ea2dd7ea7e31ec40e2b524486eee1b15236104f4db7049565a67eedce`, which the
test suite checks; this copy reproduces every published digit. Two other copies
of the file exist and do not; their checksums and the placeholder zeros are
listed in [its README](../data/thesis-2024-05-15/README.md).

**Placeholder zeros.** The CSV stores `0.0`, not a missing value, for some 2010
values: the T-bill rate, the bank premium and the three broad-money variables
for Montserrat (`MS`) and Anguilla (`AI`), and the T-bill rate and bank
premium for the Dominican Republic (`DO`). `BANK_PREM_RATE = 0` contradicts its
own definition (lending rate minus T-bill rate). The demeaned outcome-only
estimate does not use these cells. A specification with covariates in levels
does, which is why that robustness row is reported under explicit missing-data
rules ([methodology](methodology.md#robustness-adh-with-covariates-in-levels)).

## The raw snapshot

`make fetch` requests annual and monthly series and saves each response
untouched under `data/raw/<UTC date>/`, with `manifest.json` recording every
request URL, the flow version the API reported, the retrieval time (UTC) and a
sha256 per file. It writes the new directory atomically: a failed request
leaves no partial snapshot. The committed snapshot is `2026-11-23`, retrieved
at 2026-11-23T01:05:06Z. The snapshot is the pin: the IMF's vintage flows are
kept only for a few months and lag the live flow, so they are not used.

| Source | Flow or indicator | Used for |
|---|---|---|
| IMF SDMX, `MFS_IR` 9.0.0 | `MFS135` deposit, `MFS162` lending, `MFS174` savings, `GSTBILY` T-bill, `MFS166` policy rate (annual and monthly) | the interest rates and the two spreads |
| IMF SDMX, `CPI` 5.0.0 | `<ISO3>.CPI._T.IX.A`, the all-items index | inflation |
| IMF SDMX, `MFS_MA` 10.0.1 | `BM_MAI` broad money, Montserrat and Anguilla only | their broad-money growth |
| World Bank WDI | `FM.LBL.BMNY.ZG`, `FM.LBL.BMNY.GD.ZS`, `FM.LBL.BMNY.IR.ZS` | broad-money growth, to GDP, to reserves (the 14 other members) |

The WDI has no data for Montserrat and Anguilla, and a request that names them
fails, so WDI requests list only the other 14 units.

## The rebuilt panel

`analysis/03_build_panel.py` recreates the thesis variables with the thesis
formulas and writes `data/processed/panel.csv` in long format, one row per
unit, year and variable:

| Column | Meaning |
|---|---|
| `iso3`, `code`, `country` | ISO 3166 alpha-3 code, the two-letter label the thesis CSV uses, English name |
| `year`, `variable`, `value` | the annual value; missing values are left empty (NA), never 0 |
| `n_months` | how many monthly observations of the same series fall in that year; empty for a series reported annually only |
| `annual_equals_monthly_mean` | whether the annual value equals the mean of those months (within 1e-6) |
| `partial_year` | true when the annual value has fewer than 12 monthly observations |

The variables, with the thesis's names:

| Variable | Definition | Source |
|---|---|---|
| `FIDR_PA` | deposit rate (the outcome) | `MFS_IR` `MFS135` |
| `FILR_PA`, `FISR_PA`, `FITB_PA`, `FPOLM_PA` | lending, savings, T-bill and policy rates | `MFS_IR` |
| `IR_SPREAD` | lending rate minus deposit rate | derived |
| `BANK_PREM_RATE` | lending rate minus T-bill rate | derived |
| `PCPI_IX_CH` | inflation | `CPI` `IX`, see below |
| `FM2_CH` | broad-money growth | WDI; `MFS_MA` for MS and AI |
| `FM2_NGDP`, `FM2_RES` | broad money to GDP, to reserves | WDI |

- **Annual values come from the annual series.** The monthly series are used
  only to count the months behind each annual value (`n_months`). A spread's
  monthly series is the difference of its two rates in the months where both
  are reported.
- **Inflation.** CPI inflation is the annual percentage change of the IMF CPI
  5.0.0 `IX` index. It equals the thesis in 188 of the 200 country-years where
  both exist (`bridge.csv`); Belize 2011 and Barbados 2022 have no rebuilt
  value. `SRP_IX`, the alternative, ends KNA in 2023.
- **Broad money for Montserrat and Anguilla** is the annual percentage change of
  the `MFS_MA` broad-money level. Their 2010 growth, a `0.0` placeholder in the
  thesis CSV, is rebuilt from the 2009 and 2010 levels.
- **Demeaning** is done by the analyses, not stored in the panel: each unit's
  series minus its own 2010-2020 mean, and later years minus the same constant.

### Partial years

`partial_year` means fewer than 12 monthly observations: such a value is
flagged in every results table that uses it. A value from a series reported
annually only has no monthly observations to count and is not flagged. In the
rebuilt deposit rate:

- Trinidad and Tobago's (`TT`) monthly deposit series runs from 1985. Within
  2010-2025 it has a gap from 2022-01 to 2022-09, so its 2022 value rests on
  three months (October to December); 2024 has 11 months (no December) and
  2025 two (January and February). Its annual rate is 1.50 in every year
  2011-2025, so the short years do not move its value, but they are flagged
  all the same, and the gap tables in `results/update` say so (the
  thesis-data tables do not record monthly coverage).
- Barbados' (`BB`) series ends in 2022; the thesis CSV's 2023 value is a
  January-February average with no annual counterpart.
- The Dominican Republic's (`DO`) annual series ends in 2024 (its monthly data
  run to October 2025), and Fiji's (`FJ`) ends in 2024.

Thirteen of the 16 units have a 2025 deposit rate. T-bill rates are sparser:
Antigua and Barbuda, Dominica, Grenada and Saint Lucia end in 2018, Saint
Vincent and the Grenadines in 2017 and Saint Kitts and Nevis in 2013;
Montserrat, Anguilla and the Dominican Republic have none.

## The bridge check

[`results/update/bridge.csv`](../results/update/bridge.csv) compares the
rebuilt panel with the frozen thesis CSV, variable by variable, for every unit
and thesis year. `diff` is rebuilt minus thesis, and `flag` names any of:

| Flag | Meaning |
|---|---|
| `placeholder_0_in_thesis` | the thesis stores `0.0` for a missing value (12 cells) |
| `missing_in_rebuilt` | any other thesis value that the rebuilt panel lacks (3 cells) |
| `revised_2023` | a 2023 value that differs by more than 1e-6 |
| `not_reproducible_FM2_NGDP` | an `FM2_NGDP` value that differs likewise |
| `partial_year` | the rebuilt series has fewer than 12 monthly observations that year |

- The deposit, lending, savings and T-bill rates equal the thesis CSV to
  within 5e-14 for every unit over 2010-2022, apart from the
  `placeholder_0_in_thesis` cells. 2023 has small revisions: the deposit rate
  of Antigua and Barbuda and Saint Lucia; the lending rate of those two, Saint
  Vincent and the Grenadines, Montserrat and Anguilla; Antigua and Barbuda's
  savings rate; and Trinidad and Tobago's T-bill rate. Barbados' 2023 deposit
  rate (0.15 in the thesis CSV, a January-February average) has no rebuilt
  value, since its annual series ends in 2022. The lead uses only the deposit
  rate, and Antigua and Barbuda, Saint Lucia and Barbados have no weight in
  it, so its 2023 gap is unchanged on the rebuilt data. The outcome-only fit on
  the rebuilt 2010-2020 data gives the thesis weights to within 4e-14.
- `missing_in_rebuilt` marks that Barbados deposit rate and the two
  inflation values with no rebuilt counterpart, Belize 2011 and Barbados 2022.
- `FM2_NGDP` cannot be reproduced from the current WDI: 41 of 177 values match,
  with revisions of up to 23 pp. The reported covariates-in-levels robustness
  row uses the thesis CSV, so this would matter only for such a fit on the
  rebuilt panel.
- **The flags are not a complete list of revisions.** `revised_2023` covers
  2023 only. Earlier years are revised too in the current IMF and WDI
  vintages, without a flag: inflation (`PCPI_IX_CH`) for 2018-2022, broad-money
  growth (`FM2_CH`) and broad money to reserves (`FM2_RES`). Read `diff`, not
  `flag`, to see every difference.

## Canonical test datasets

`data/third_party/` holds the data of three published synthetic-control
studies, used only to test the estimators: the Basque Country (Abadie &
Gardeazabal 2003), California's Proposition 99 (Abadie, Diamond & Hainmueller
2010) and West Germany (Abadie, Diamond & Hainmueller 2015). Each directory's
`SOURCE.md` records the URL or DOI, version, date, sha256 and licence.

## The thesis and slides PDFs

[`docs/thesis.pdf`](thesis.pdf) and [`docs/defense-slides.pdf`](defense-slides.pdf)
are the thesis as submitted (17 May 2024) and the slides of its defence (June
2024). They are copies of the originals with their Title and Author metadata
rewritten, with `pikepdf`, in the document information dictionary and the XMP
packet (the thesis's metadata still carried the university template's title,
"WORK PROJECT HANDBOOK", and its author), and no Producer field. The author's
name on the thesis's title page and on the first slide is shortened to "Tomás
Nunes", in the same font, size and place; every other page, and all other
text, is unchanged. They are not under the documentation licence: see
[`LICENSE-docs`](../LICENSE-docs).

| File | Title | sha256 of the original | sha256 of this copy |
|---|---|---|---|
| `thesis.pdf` | On Central Bank Digital Currencies: What Can We Learn from the Recent Experience of The Bahamas? | `70b55b9198fab874c5f2ff01806b18c035fe53e458491fc6bcc245d11a1e285e` | `ad42a554225531978cb42fe72d465922ac9db437eb80b3cb0b547192f53a8703` |
| `defense-slides.pdf` | On the Impact of Central Bank Digital Currencies | `ac7293ee5ef9b656c115f251c6d4abe4727d5db0ed6471a020c1510523955c8e` | `3b380374e3e39ccce15a43b0a996ee53a53cb4e48f07126ff399e2aaab247e3e` |
