# SPDX-License-Identifier: GPL-2.0-only
"""``make fetch``: pull every series and write an atomic, manifested snapshot.

All responses are fetched into memory first, so a failed request writes
nothing. :func:`write_snapshot` then writes into a temporary directory next to
the target and renames it to ``<root>/<UTC date>/`` in one step, so a snapshot
directory is either complete or absent. ``<root>/CURRENT`` is a plain text
file holding the name of the snapshot in use.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import httpx

from cbdc_scm import paths
from cbdc_scm.data import COUNTRIES, TIMEOUT_SECONDS, RawFile
from cbdc_scm.data.fetch_imf import IMF_DETAIL, IMF_SERIES, fetch_imf
from cbdc_scm.data.fetch_wdi import WDI_SERIES, fetch_wdi

RAW = paths.REPO / "data" / "raw"
# Above this many bytes in total, files are stored gzipped (`<name>.gz`).
GZIP_ABOVE_BYTES = 5_000_000


def fetch_all(client: httpx.Client) -> list[RawFile]:
    files = []
    for flow, series in IMF_SERIES.items():
        for freq in series.freqs:
            files += fetch_imf(
                flow,
                series.version,
                series.countries,
                series.indicators,
                freq,
                client=client,
            )
            print(f"IMF {flow} {freq}: {len(series.countries)} responses", flush=True)
    files += fetch_wdi(WDI_SERIES, COUNTRIES, client=client)
    print(f"WDI: {len(WDI_SERIES)} responses", flush=True)
    return files


def _new_snapshot_dir(root: Path, retrieved: datetime) -> Path:
    """``root/<UTC date>/``; raises ``FileExistsError`` if it exists."""
    target = root / retrieved.strftime("%Y-%m-%d")
    if target.exists():
        raise FileExistsError(f"{target} already exists; remove it to fetch again")
    return target


def write_snapshot(files: list[RawFile], root: Path) -> Path:
    """Write ``files`` and ``manifest.json`` to ``root/<UTC date>/``; update CURRENT."""
    retrieved = datetime.now(UTC)
    target = _new_snapshot_dir(root, retrieved)
    compress = sum(len(f.content) for f in files) > GZIP_ABOVE_BYTES
    root.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".snapshot-", dir=root))
    try:
        entries = []
        for f in files:
            path = f.path + ".gz" if compress else f.path
            stored = gzip.compress(f.content, mtime=0) if compress else f.content
            (tmp / path).parent.mkdir(parents=True, exist_ok=True)
            (tmp / path).write_bytes(stored)
            entries.append(
                {
                    "url": f.url,
                    "flow": f.flow,
                    "version": f.version,
                    "sha256": hashlib.sha256(stored).hexdigest(),
                    "path": path,
                }
            )
        manifest = {
            "retrieved_utc": retrieved.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "imf_detail": IMF_DETAIL,
            "gzip": compress,
            "files": entries,
        }
        (tmp / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        tmp.rename(target)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    (root / "CURRENT").write_text(target.name + "\n")
    return target


def main(root: Path = RAW, client: httpx.Client | None = None) -> Path:
    """Fetch every series and write the snapshot under ``root``; return its path.

    Refuses before fetching anything if today's snapshot already exists.
    """
    _new_snapshot_dir(root, datetime.now(UTC))
    if client is None:
        with httpx.Client(timeout=TIMEOUT_SECONDS) as own:
            return main(root, own)
    target = write_snapshot(fetch_all(client), root)
    print(f"snapshot written: {target.name} (CURRENT updated)")
    return target


if __name__ == "__main__":
    main()
