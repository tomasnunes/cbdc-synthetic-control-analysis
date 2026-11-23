# Data notice

Nothing under `data/` is covered by the code licence (GPL-2.0-only, `LICENSE`)
or by the documentation licence (CC BY 4.0). Each dataset keeps its own terms,
set out below. The recorded API responses in `tests/data/responses/` are IMF
and World Bank data under the same terms as `data/raw/`. The fixtures under
`tests/fixtures/` that embed these datasets keep the same terms.

| Path | Source | Terms |
|---|---|---|
| `data/raw/<date>/imf/` | International Monetary Fund, SDMX API | IMF Special Terms for Statistical Data |
| `data/raw/<date>/wdi/` | World Bank, World Development Indicators | CC BY 4.0 |
| `data/thesis-2024-05-15/` | compiled for the thesis in 2024 from IMF and World Bank series | the IMF and World Bank terms below |
| `data/processed/` | derived from `data/raw/` (see the transformation statement) | the IMF and World Bank terms below |
| `data/third_party/<dataset>/` | test data from published synthetic-control studies | its own licence, recorded in its `SOURCE.md` |

## IMF data

`data/raw/<date>/imf/` holds untouched responses from the IMF SDMX 2.1 API
(`https://api.imf.org/external/sdmx/2.1`), requested with `?detail=dataonly`.
`data/raw/<date>/manifest.json` records each request URL, the flow and version
the response reported, the retrieval time (UTC) and a sha256 per file.

The IMF's Copyright and Usage terms
(<https://www.imf.org/en/About/copyright-and-terms>), section "Special Terms for
Statistical Data", allow the data to be copied, published, distributed and used
for derivative works, provided that:

- the IMF is credited as the source;
- any material transformation is stated explicitly, together with the source;
- commercial reuse has the IMF's prior permission, requested by e-mail to
  copyright [at] imf.org.

The IMF provides the data "as is" and does not endorse this repository.

**Attribution, per flow:**

- Source: International Monetary Fund, Monetary and Financial Statistics (MFS),
  Interest Rate (`MFS_IR`, version 9.0.0),
  <https://data.imf.org/en/datasets/IMF.STA:MFS_IR>.
- Source: International Monetary Fund, Consumer Price Index (`CPI`, version
  5.0.0), <https://data.imf.org/en/datasets/IMF.STA:CPI>.
- Source: International Monetary Fund, Monetary and Financial Statistics (MFS),
  Monetary Aggregates (`MFS_MA`, version 10.0.1),
  <https://data.imf.org/en/datasets/IMF.STA:MFS_MA>.

## World Bank data

`data/raw/<date>/wdi/` holds untouched responses from the World Bank API
(`https://api.worldbank.org/v2`) for `FM.LBL.BMNY.ZG`, `FM.LBL.BMNY.GD.ZS` and
`FM.LBL.BMNY.IR.ZS`.

**Attribution:** Source: World Bank, World Development Indicators,
<https://datacatalog.worldbank.org/search/dataset/0037712/World-Development-Indicators>.
Licensed under the Creative Commons Attribution 4.0 International licence
(<https://creativecommons.org/licenses/by/4.0/>).

The World Bank's terms (<https://www.worldbank.org/ext/en/legal/terms-conditions>)
include a no-endorsement clause: this repository does not claim, and must not be
taken to imply, that the World Bank Group or any of its member institutions
took part in, sponsored, approved or endorsed this use of the data.

## Transformation statement

The files under `data/raw/` are the API responses exactly as received. Everything
derived from them (`data/processed/` and the update results under `results/`)
has been transformed by this repository, not by the IMF or the World Bank:

- annual rates are taken from the annual series; monthly series are used only to
  count how many months stand behind each annual value;
- inflation is the annual percentage change of the CPI index (`IX`);
- broad money growth for Montserrat and Anguilla is the annual percentage change
  of the `MFS_MA` broad money level;
- the interest-rate spread and the bank premium are differences between
  published rates;
- variables are demeaned by each country's 2010–2020 mean;
- synthetic-control weights, gaps and test statistics are estimated from these
  variables.

## Third-party test data

`data/third_party/` holds the datasets used to test the synthetic-control code.
Each carries its own licence, recorded with its source, version, date and
checksum in its `SOURCE.md`:

- `basque/`: GPL (>= 2), the licence of the R package Synth;
- `prop99/`: MIT, the licence of the R package tidysynth;
- `germany/`: CC0 1.0 Universal.
