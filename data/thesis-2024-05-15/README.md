# Frozen thesis dataset (15 May 2024)

`synthetic-control-dataset-bahamas-yearly.csv` is the annual panel the thesis
used, frozen as it stood on 15 May 2024. It is read-only: nothing in this
repository rewrites it.

## Provenance

- Dated 15 May 2024.
- Validated against the published numbers: this copy reproduces every digit the
  thesis reports.

## Checksum

```
08e6f26ea2dd7ea7e31ec40e2b524486eee1b15236104f4db7049565a67eedce  synthetic-control-dataset-bahamas-yearly.csv
```

The test suite checks this value (`tests/test_scaffold.py`).

## Rejected copies

Two other copies of the file exist and do not reproduce the published numbers.
They are not used.

| Copy | sha256 (prefix) |
|---|---|
| the GitHub copy | `d3015aff...` |
| `synthetic-control-dataset-bahamas-yearly-2.csv` | `b49657dc...` |

## Placeholder zeros

The CSV stores `0.0` where the value is in fact missing. These cells are not
real zeros and must be treated as NA wherever a specification uses them in
levels:

| Unit | Year | Variables |
|---|---|---|
| MS | 2010 | `FITB_PA`, `BANK_PREM_RATE`, `FM2_CH`, `FM2_NGDP`, `FM2_RES` |
| AI | 2010 | `FITB_PA`, `BANK_PREM_RATE`, `FM2_CH`, `FM2_NGDP`, `FM2_RES` |
| DO | 2010 | `FITB_PA`, `BANK_PREM_RATE` |

`BANK_PREM_RATE = 0` also contradicts its own definition (lending rate minus
T-bill rate). The demeaned specification is unaffected; a levels specification
is.
