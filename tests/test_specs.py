# SPDX-License-Identifier: GPL-2.0-only
"""Shared case specifications and the third-party datasets they read."""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import re

import pandas as pd

from cbdc_scm import paths, specs

DATASETS = ("basque", "prop99", "germany")
SHA256_ROW = re.compile(
    r"^\| sha256 of `data\.csv` \| `([0-9a-f]{64})` \|$", re.MULTILINE
)


@functools.cache
def read_data(rel: str) -> pd.DataFrame:
    return pd.read_csv(paths.REPO / rel)


def test_specs_load_and_paths_exist():
    cases = specs.load()
    assert cases
    for name, case in cases.items():
        assert case.name == name
        assert (paths.REPO / case.data).is_file(), case.data


def test_prop99_california_is_3():
    d = read_data("data/third_party/prop99/data.csv")
    names = d.groupby("state")["statename"].unique()
    assert names.map(len).eq(1).all()
    assert names.index.tolist() == list(range(1, 40))
    assert names[3][0] == "California"
    assert d["statename"].nunique() == 39
    assert sorted(d["year"].unique()) == list(range(1970, 2001))


def test_third_party_checksums():
    folders = sorted(p.name for p in paths.THIRD_PARTY.iterdir() if p.is_dir())
    assert folders == sorted(DATASETS)
    for name in DATASETS:
        folder = paths.THIRD_PARTY / name
        recorded = SHA256_ROW.findall((folder / "SOURCE.md").read_text())
        assert len(recorded) == 1, f"{name}/SOURCE.md must record one data.csv sha256"
        actual = hashlib.sha256((folder / "data.csv").read_bytes()).hexdigest()
        assert actual == recorded[0], name


def test_case_values():
    cases = specs.load()
    entries = json.loads(specs.SPECS_JSON.read_text())["cases"]
    assert len(entries) == len(cases)  # no duplicate names
    assert set(cases) == {
        "thesis_main",
        "thesis_default_optim",
        "thesis_window_2014",
        "thesis_window_2014_redemeaned",
        *(f"thesis_loo_{c}" for c in (4, 5, 7, 8, 13, 14, 16)),
        *(f"thesis_placebo_{u}" for u in range(2, 17)),
        "basque",
        "prop99",
        "germany_main",
        "germany_train",
        "germany_cv",
    }

    main = cases["thesis_main"]
    assert paths.REPO / main.data == paths.THESIS_CSV
    assert main.dependent == "FIDR_PA_DM"
    assert main.predictors == [
        "PCPI_IX_CH_DM",
        "FILR_PA_DM",
        "FISR_PA_DM",
        "IR_SPREAD_DM",
        "FITB_PA_DM",
        "BANK_PREM_RATE_DM",
        "FM2_CH_DM",
        "FM2_NGDP_DM",
        "FM2_RES_DM",
    ]
    assert main.special_predictors == []
    assert (main.treated, main.controls) == (1, list(range(2, 17)))
    assert main.prior == main.optimize == list(range(2010, 2021))
    assert main.plot == list(range(2010, 2024))
    assert (main.runs, main.ipop) == (["All"], None)
    assert (
        dataclasses.replace(
            cases["thesis_default_optim"], name="thesis_main", runs=["All"]
        )
        == main
    )
    assert cases["thesis_default_optim"].runs == ["default"]
    for c in (4, 5, 7, 8, 13, 14, 16):
        loo = cases[f"thesis_loo_{c}"]
        assert (
            dataclasses.replace(loo, name="thesis_main", controls=main.controls) == main
        )
        assert loo.controls == [u for u in range(2, 17) if u != c]
    for u in range(2, 17):
        placebo = cases[f"thesis_placebo_{u}"]
        assert (
            dataclasses.replace(
                placebo, name="thesis_main", treated=1, controls=main.controls
            )
            == main
        )
        assert (placebo.treated, placebo.controls) == (
            u,
            [v for v in range(1, 17) if v != u],
        )
    window = cases["thesis_window_2014"]
    assert window.prior == window.optimize == list(range(2014, 2021))
    assert window.plot == list(range(2014, 2024))
    assert window.runs == ["All"]
    redemeaned = cases["thesis_window_2014_redemeaned"]
    assert redemeaned.demean == window.prior
    assert (
        dataclasses.replace(redemeaned, name="thesis_window_2014", demean=None)
        == window
    )
    assert all(
        case.demean is None for name, case in cases.items() if name != redemeaned.name
    )

    basque = cases["basque"]
    assert (basque.treated, basque.controls) == (17, [*range(2, 17), 18])
    assert (basque.dependent, basque.runs) == ("gdpcap", ["default"])

    prop99 = cases["prop99"]
    assert prop99.predictors == ["lnincome", "age15to24", "retprice"]
    assert prop99.special_predictors == [
        ("beer", list(range(1984, 1989)), "mean"),
        ("cigsale", [1988], "mean"),
        ("cigsale", [1980], "mean"),
        ("cigsale", [1975], "mean"),
    ]
    assert (prop99.treated, prop99.controls) == (3, [u for u in range(1, 40) if u != 3])
    assert prop99.prior == list(range(1980, 1989))
    assert prop99.optimize == list(range(1970, 1989))
    assert prop99.plot == list(range(1970, 2001))
    assert (prop99.runs, prop99.ipop) == (["default"], None)

    gmain = cases["germany_main"]
    assert gmain.predictors == ["gdp", "trade", "infrate"]
    assert gmain.special_predictors == [
        ("industry", list(range(1981, 1991)), "mean"),
        ("schooling", [1980, 1985], "mean"),
        ("invest80", [1980], "mean"),
    ]
    assert gmain.treated == 7
    assert gmain.controls == [1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 14, 16, 18, 19, 20, 21]
    assert gmain.prior == list(range(1981, 1991))
    assert gmain.optimize == list(range(1960, 1990))
    assert gmain.plot == list(range(1960, 2004))
    assert (gmain.runs, gmain.ipop) == (["default"], None)

    train = cases["germany_train"]
    assert train.special_predictors == [
        ("industry", list(range(1971, 1981)), "mean"),
        ("schooling", [1970, 1975], "mean"),
        ("invest70", [1980], "mean"),
    ]
    assert train.prior == list(range(1971, 1981))
    assert train.optimize == list(range(1981, 1991))
    assert train.ipop == {"margin": 0.005, "sigf": 7, "bound": 6}
    assert train.runs == ["default_adhipop"]
    assert (
        dataclasses.replace(
            train,
            name="germany_main",
            special_predictors=gmain.special_predictors,
            prior=gmain.prior,
            optimize=gmain.optimize,
            runs=["default"],
            ipop=None,
        )
        == gmain
    )

    cv = cases["germany_cv"]
    assert cv.runs == ["customV_from_train"]
    assert dataclasses.replace(cv, name="germany_main", runs=["default"]) == gmain


def test_specs_match_their_data():
    for case in specs.load().values():
        d = read_data(case.data)
        variables = [
            case.unit_variable,
            case.unit_names_variable,
            case.time_variable,
            case.dependent,
            *case.predictors,
            *(sp.variable for sp in case.special_predictors),
        ]
        assert set(variables) <= set(d.columns), case.name
        units = set(d[case.unit_variable])
        assert case.treated in units and set(case.controls) <= units, case.name
        assert case.treated not in case.controls, case.name
        years = set(d[case.time_variable])
        windows = [
            case.prior,
            case.optimize,
            case.plot,
            case.demean or [],
            *(sp.years for sp in case.special_predictors),
        ]
        assert all(set(w) <= years for w in windows), case.name
        assert all(sp.op == "mean" for sp in case.special_predictors), case.name
