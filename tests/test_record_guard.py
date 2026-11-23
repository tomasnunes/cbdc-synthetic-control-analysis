# SPDX-License-Identifier: GPL-2.0-only
"""The R targets (`make r-record`, `r-robustness`, `crosscheck-r`) refuse to run
off the record platform, before R starts."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from cbdc_scm import paths

FAKE_R = '#!/bin/sh\ntouch "$CBDC_R_MARKER"\nexit 1\n'


def record_hashes() -> dict[str, str]:
    """sha256 of every file the R record owns (fixtures, SHA256SUMS, R results)."""
    return {
        str(p.relative_to(paths.REPO)): hashlib.sha256(p.read_bytes()).hexdigest()
        for root in (paths.FIXTURES, paths.R_RECORD)
        if root.is_dir()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


@pytest.mark.skipif(shutil.which("make") is None, reason="make not installed")
@pytest.mark.parametrize("target", ["r-record", "r-robustness", "crosscheck-r"])
def test_r_target_refuses_off_platform(target, monkeypatch, tmp_path):
    # Stand-ins for R that leave a marker: the platform check must come first
    # and must not need R at all.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name in ("R", "Rscript"):
        stub = bin_dir / name
        stub.write_text(FAKE_R)
        stub.chmod(0o755)
    marker = tmp_path / "r-was-called"
    out = tmp_path / "record"
    monkeypatch.setenv("CBDC_FAKE_UNAME", "Linux")
    monkeypatch.setenv("CBDC_R_MARKER", str(marker))
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")

    before = record_hashes()
    result = subprocess.run(
        ["make", "-C", str(paths.REPO), target, f"RECORD_OUT={out}"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert result.returncode != 0
    assert "Darwin arm64" in result.stderr
    assert not marker.exists(), "R was started before the platform check"
    assert not Path(out).exists()
    assert record_hashes() == before
