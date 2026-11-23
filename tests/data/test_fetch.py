# SPDX-License-Identifier: GPL-2.0-only
"""IMF and World Bank fetchers and the raw snapshot, against recorded responses."""

from __future__ import annotations

import gzip
import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from cbdc_scm import data
from cbdc_scm.data import COUNTRIES, snapshot
from cbdc_scm.data.fetch_imf import (
    IMF_ACCEPT,
    IMF_SERIES,
    fetch_imf,
    imf_url,
    parse_imf_csv,
)
from cbdc_scm.data.fetch_wdi import WDI_SERIES, fetch_wdi

RESPONSES = Path(__file__).parent / "responses"
# BHS, the five MFS_IR rates, annual, ?detail=dataonly (recorded 2026-11-23).
IMF_CSV = (RESPONSES / "imf_mfs_ir_bhs_a.csv").read_bytes()
# FM.LBL.BMNY.ZG for the 14 WDI members (recorded 2026-11-22).
WDI_JSON = (RESPONSES / "wdi_fm_lbl_bmny_zg.json").read_bytes()

MFS_IR = IMF_SERIES["MFS_IR"]
# A request from the middle of the run: everything before it succeeds.
TARGET = imf_url("MFS_IR", MFS_IR.version, "BRB", MFS_IR.indicators, "M")


@pytest.fixture(autouse=True)
def online(monkeypatch):
    """Run as `make fetch` does (CBDC_OFFLINE unset), without retry delays."""
    monkeypatch.delenv("CBDC_OFFLINE", raising=False)
    monkeypatch.setattr(data, "BACKOFF_SECONDS", 0.0)


def mock_client(overrides=None, seen=None) -> httpx.Client:
    """Serve the recorded responses; ``overrides`` maps a URL to (status, body)."""
    overrides = overrides or {}

    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        url = str(request.url)
        if url in overrides:
            status, body = overrides[url]
            return httpx.Response(status, content=body)
        body = WDI_JSON if request.url.host == "api.worldbank.org" else IMF_CSV
        return httpx.Response(200, content=body)

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_offline_guard(monkeypatch):
    monkeypatch.setenv("CBDC_OFFLINE", "1")
    seen = []
    client = mock_client(seen=seen)
    with pytest.raises(RuntimeError, match="offline"):
        fetch_imf(
            "MFS_IR", MFS_IR.version, ["BHS"], MFS_IR.indicators, "A", client=client
        )
    with pytest.raises(RuntimeError, match="offline"):
        fetch_wdi(WDI_SERIES, ["BHS"], client=client)
    assert seen == []


def test_parses_recorded_imf_csv():
    rows = parse_imf_csv(IMF_CSV, "recorded")
    assert list(rows.columns) == ["country", "indicator", "period", "value"]
    assert set(rows.country) == {"BHS"}
    assert set(rows.indicator) == set(MFS_IR.indicators)
    deposit = rows[rows.indicator == "MFS135_RT_PT_A_PT"].set_index("period").value
    assert deposit["2010"] == 3.440833333333335
    assert deposit.index.max() == "2025"

    # Multi-dimension series keys (CPI) join like the request key; empty
    # observations are dropped.
    cpi = (
        b"DATAFLOW,COUNTRY,INDEX_TYPE,COICOP_1999,TYPE_OF_TRANSFORMATION,"
        b"FREQUENCY,TIME_PERIOD,OBS_VALUE,SCALE\n"
        b"IMF.STA:CPI(5.0.0),BHS,CPI,_T,IX,A,1900,,\n"
        b"IMF.STA:CPI(5.0.0),BHS,CPI,_T,IX,A,2020,101.5,\n"
    )
    rows = parse_imf_csv(cpi, "inline")
    assert rows.to_dict("records") == [
        {"country": "BHS", "indicator": "CPI._T.IX", "period": "2020", "value": 101.5}
    ]


def test_http_error_no_partial_snapshot(tmp_path):
    (tmp_path / "CURRENT").write_text("2026-01-01\n")
    seen = []
    client = mock_client({TARGET: (500, b"server error")}, seen)
    with pytest.raises(RuntimeError, match=re.escape(TARGET)):
        snapshot.main(root=tmp_path, client=client)
    assert sum(str(r.url) == TARGET for r in seen) == 1 + data.RETRIES
    assert [p.name for p in tmp_path.iterdir()] == ["CURRENT"]
    assert (tmp_path / "CURRENT").read_text() == "2026-01-01\n"


@pytest.mark.parametrize("missing", ["OBS_VALUE", "TIME_PERIOD"])
def test_unexpected_columns_raise(tmp_path, missing):
    header = [
        "DATAFLOW",
        "COUNTRY",
        "INDICATOR",
        "FREQUENCY",
        "TIME_PERIOD",
        "OBS_VALUE",
    ]
    row = ["IMF.STA:MFS_IR(9.0.0)", "BRB", "MFS135_RT_PT_A_PT", "M", "2020-M01", "1.5"]
    i = header.index(missing)
    del header[i], row[i]
    body = f"{','.join(header)}\n{','.join(row)}\n".encode()
    with pytest.raises(ValueError, match=missing) as err:
        snapshot.main(root=tmp_path, client=mock_client({TARGET: (200, body)}))
    assert TARGET in str(err.value)
    assert list(tmp_path.iterdir()) == []


def test_empty_body_raises(tmp_path):
    header_only = IMF_CSV.splitlines(keepends=True)[0]
    with pytest.raises(ValueError, match=re.escape(TARGET)):
        snapshot.main(root=tmp_path, client=mock_client({TARGET: (200, header_only)}))
    assert list(tmp_path.iterdir()) == []


def test_second_fetch_same_day_refuses_before_fetching(tmp_path):
    today = datetime.now(UTC).strftime("%Y-%m-%d")
    (tmp_path / today).mkdir()
    seen = []

    with pytest.raises(FileExistsError, match=today):
        snapshot.main(root=tmp_path, client=mock_client(seen=seen))

    assert seen == []


def test_wdi_excludes_msr_aia():
    seen = []
    files = fetch_wdi(WDI_SERIES, COUNTRIES, client=mock_client(seen=seen))
    assert len(seen) == len(files) == len(WDI_SERIES)
    members = sorted(set(COUNTRIES) - {"MSR", "AIA"})
    for request in seen:
        assert "MSR" not in str(request.url) and "AIA" not in str(request.url)
        assert sorted(request.url.path.split("/")[3].split(";")) == members


def test_manifest_schema(tmp_path):
    seen = []
    out = snapshot.main(root=tmp_path, client=mock_client(seen=seen))
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([out.name, "CURRENT"])
    assert (tmp_path / "CURRENT").read_text() == out.name + "\n"

    manifest = json.loads((out / "manifest.json").read_text())
    assert {"retrieved_utc", "files"} <= manifest.keys()
    retrieved = datetime.fromisoformat(manifest["retrieved_utc"])
    assert retrieved.tzinfo == UTC
    assert out.name == retrieved.strftime("%Y-%m-%d")
    assert manifest["imf_detail"] == "dataonly"
    assert manifest["gzip"] is False

    entries = manifest["files"]
    assert [e["url"] for e in entries] == [str(r.url) for r in seen]
    for entry in entries:
        assert set(entry) == {"url", "flow", "version", "sha256", "path"}
        stored = (out / entry["path"]).read_bytes()
        assert hashlib.sha256(stored).hexdigest() == entry["sha256"]
    # Flow and version are what each response reports, not what was asked.
    imf = [e for e in entries if "api.imf.org" in e["url"]]
    assert {(e["flow"], e["version"]) for e in imf} == {("MFS_IR", "9.0.0")}
    assert all("detail=dataonly" in e["url"] for e in imf)
    wdi = [e for e in entries if "api.worldbank.org" in e["url"]]
    assert {(e["flow"], e["version"]) for e in wdi} == {
        ("FM.LBL.BMNY.ZG", "2026-11-11")
    }
    assert all(
        r.headers["Accept"] == IMF_ACCEPT for r in seen if r.url.host == "api.imf.org"
    )


def test_large_snapshot_is_gzipped(tmp_path, monkeypatch):
    monkeypatch.setattr(snapshot, "GZIP_ABOVE_BYTES", 4)
    files = [
        data.RawFile("imf/a.csv", "https://example.test/a", "F", "1.0", b"a,b\n1,2\n")
    ]
    out = snapshot.write_snapshot(files, tmp_path)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["gzip"] is True
    [entry] = manifest["files"]
    assert entry["path"] == "imf/a.csv.gz"
    stored = (out / entry["path"]).read_bytes()
    assert hashlib.sha256(stored).hexdigest() == entry["sha256"]
    assert gzip.decompress(stored) == b"a,b\n1,2\n"
