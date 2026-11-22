# West German reunification data (Abadie, Diamond and Hainmueller 2015)

`data.csv` is the replication file `repgermany.dta` of Abadie, Diamond and
Hainmueller (2015), from Harvard Dataverse, converted to CSV.

| | |
|---|---|
| Source | Hainmueller, J. (2014). Replication data for: Comparative Politics and the Synthetic Control Method. Harvard Dataverse, version 2.1. File `repgermany.dta` (Dataverse file id 2457914, original format): <https://dataverse.harvard.edu/api/access/datafile/2457914?format=original> |
| DOI | [10.7910/DVN/24714](https://doi.org/10.7910/DVN/24714), version 2.1: <https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/24714&version=2.1> |
| Version | Dataverse version 2.1 (released 2015-05-27). The same file (id 2457914, md5 `83bb9922938ffa27846f4a7577f625dc` as listed by Dataverse) is in versions 1.0 to 2.1. |
| Retrieved | 2026-11-22 (`repgermany.dta` sha256 `afa8cbb2812c11b45243c3523c8801b4450b5c18ab2149a3fa07f4cd7005c24e`) |
| Licence | CC0 1.0 Universal Public Domain Dedication, the licence Dataverse records for versions 2.0 and 2.1 |
| Contents | 748 rows: 17 countries (`code` 1–10, 12, 14, 16, 18–21; 7 is West Germany), 1960–2003 |
| sha256 of `data.csv` | `c59ff635faaf43729eaefdf5e9a4584fc3112a56fdab84b9ac5f78e1b6302e83` |

Original study: Abadie, A., Diamond, A. and Hainmueller, J. (2015).
Comparative politics and the synthetic control method. *American Journal of
Political Science* 59(2), 495–510.
[doi:10.1111/ajps.12116](https://doi.org/10.1111/ajps.12116)

## Terms of use by version

- **2.0 and 2.1 (pinned):** CC0 1.0. Dataverse's community norms ask for a
  citation of the data set, given above.
- **1.0:** no terms recorded ("made available without information on how it
  can be used").
- **3 (released 2026-05-11):** replaces the file with `repgermany_updated` and
  states only that the data set "is made available with limited information
  on how it can be used". It is not used here.

## Transformation

- Column `index` is renamed `code`. Every other column, and the row order, is
  as in the `.dta`.
- Single-precision values are written with 8 significant digits (`%.8g`);
  `index`, `year` and `gdp` come out as integers. Missing values are empty
  fields.
- The decimals differ from the `.dta`'s single-precision values by at most
  4.6e-8 relative. ADH's own script reads the `.dta` directly.
- The result is identical, cell for cell, to the CSV that produced the 2026
  replication's earlier West Germany runs (that copy had CRLF line endings).

## Script

Run in an empty directory, with Python 3 and pandas (pandas 3.1.1 was used):

```sh
curl -fsSL -o repgermany.dta "https://dataverse.harvard.edu/api/access/datafile/2457914?format=original"
python3 - <<'PY'
import csv

import pandas as pd

d = pd.read_stata("repgermany.dta").rename(columns={"index": "code"})
with open("data.csv", "w", newline="") as fh:
    out = csv.writer(fh, lineterminator="\n")
    out.writerow(d.columns)
    for row in d.itertuples(index=False):
        out.writerow("" if pd.isna(v) else v if isinstance(v, str) else format(float(v), ".8g")
                     for v in row)
PY
```
