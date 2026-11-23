# Basque Country terrorism data (Abadie and Gardeazabal 2003)

`data.csv` is the `basque` data set shipped with the R package Synth 1.1-8,
written out unchanged by R's `write.csv`.

| | |
|---|---|
| Source | R package Synth 1.1-8, data set `basque`: <https://cran.r-project.org/src/contrib/Archive/Synth/Synth_1.1-8.tar.gz> (tarball sha256 `192ccbb13aee58bc235827fcad0302de91454dece419849f4b04e1140ee7c46e`) |
| DOI | [10.32614/CRAN.package.Synth](https://doi.org/10.32614/CRAN.package.Synth) |
| Version | 1.1-8 (on CRAN 2023-06-02) |
| Retrieved | 2026-11-22 |
| Licence | GPL (>= 2), the licence of Synth. The GPL-2.0 text is in the repository's `LICENSE`. |
| Contents | 774 rows: 18 regions (`regionno` 1–18; 17 is the Basque Country), 1955–1997 |
| sha256 of `data.csv` | `2174d519f924d415cf19d8e77c16bf3bf24231260d12da51e13a9129d52c8391` |

Original study: Abadie, A. and Gardeazabal, J. (2003). The economic costs of
conflict: a case study of the Basque Country. *American Economic Review*
93(1), 113–132. [doi:10.1257/000282803321455188](https://doi.org/10.1257/000282803321455188)

## Transformation

None. The R object is written as it is: strings quoted, missing values as
`NA`, numbers with R's 15 significant digits.

## Script

Run in an empty directory, with Synth 1.1-8 installed (R 4.3.3 was used):

```r
stopifnot(packageVersion("Synth") == "1.1-8")
data("basque", package = "Synth")
write.csv(basque, "data.csv", row.names = FALSE)
```

Synth does not lazy-load its data, so `Synth::basque` does not work;
`data()` does.
