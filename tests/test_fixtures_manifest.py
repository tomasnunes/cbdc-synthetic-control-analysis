# SPDX-License-Identifier: GPL-2.0-only
"""tests/fixtures/SHA256SUMS lists every fixture file, with its current hash."""

from __future__ import annotations

import hashlib

from cbdc_scm import paths
from cbdc_scm.scm import hexio

MANIFEST = paths.FIXTURES / "SHA256SUMS"


def manifest() -> dict[str, str]:
    """``name -> sha256`` from SHA256SUMS (``<hex>  <name>`` lines)."""
    entries = {}
    for line in MANIFEST.read_text().splitlines():
        digest, name = line.split("  ", 1)
        assert name not in entries, f"{name} listed twice"
        entries[name] = digest
    return entries


def fixture_files() -> set[str]:
    """Every fixture file on disk, except the manifest and hidden files.

    Mirrors R's ``list.files(recursive = TRUE)`` in ``write_sha256sums()``.
    """
    names = set()
    for p in paths.FIXTURES.rglob("*"):
        rel = p.relative_to(paths.FIXTURES)
        hidden = any(part.startswith(".") for part in rel.parts)
        if p.is_file() and not hidden and rel.as_posix() != MANIFEST.name:
            names.add(rel.as_posix())
    return names


def test_fixture_manifest_matches():
    for name, digest in manifest().items():
        path = paths.FIXTURES / name
        assert path.is_file(), f"{name} is listed but missing"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name


def test_every_fixture_is_listed():
    assert fixture_files() == set(manifest())


def test_fixtures_are_hex_json():
    # hexio.load raises on a decimal float, so this proves no fixture is decimal.
    names = sorted(n for n in fixture_files() if n.endswith(".json"))
    assert names, "no JSON fixtures found"
    for name in names:
        hexio.load(paths.FIXTURES / name)
