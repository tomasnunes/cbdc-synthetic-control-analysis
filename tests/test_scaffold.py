# SPDX-License-Identifier: GPL-2.0-only
"""Scaffold tests: frozen data checksum, privacy guard, paths, offline guard."""

from __future__ import annotations

import hashlib
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from cbdc_scm import offline, paths

SCRIPT = paths.REPO / "scripts" / "privacy_check.py"
NOREPLY = "17837309+tomasnunes@users.noreply.github.com"
# Built from pieces so that this file does not trip the guard it tests.
USER_PATH = "/" + "Users/someone/x"
EMAIL = "a" + "@" + "b.com"
OTHER_EMAIL = "x" + "@" + "y.org"
GIT_ENV = {
    **os.environ,
    "GIT_AUTHOR_NAME": "T",
    "GIT_AUTHOR_EMAIL": NOREPLY,
    "GIT_COMMITTER_NAME": "T",
    "GIT_COMMITTER_EMAIL": NOREPLY,
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null", *args],
        cwd=repo,
        env=GIT_ENV,
        check=True,
        capture_output=True,
    )


def make_repo(root: Path, files: dict[str, str]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    git(root, "init", "-q")
    for rel, text in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
    git(root, "add", "-A")
    return root


def check(repo: Path, *flags: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--root", str(repo), *flags],
        check=False,
        capture_output=True,
        text=True,
    )


def test_thesis_csv_checksum():
    assert sha256(paths.THESIS_CSV) == (
        "08e6f26ea2dd7ea7e31ec40e2b524486eee1b15236104f4db7049565a67eedce"
    )


def test_privacy_check_flags_planted_path(tmp_path):
    bad = make_repo(tmp_path / "bad", {"notes.txt": f"see {USER_PATH} and {EMAIL}\n"})
    result = check(bad)
    assert result.returncode == 1
    assert "notes.txt:1" in result.stdout

    good = make_repo(tmp_path / "good", {"notes.txt": f"contact {NOREPLY}\n"})
    assert check(good).returncode == 0


def test_privacy_check_flags_other_forbidden_patterns(tmp_path):
    for i, text in enumerate(["/private" + "/tmp/x", "-" + "Users" + "-tomas-x"]):
        repo = make_repo(tmp_path / f"r{i}", {"a.txt": text + "\n"})
        assert check(repo).returncode == 1


def test_privacy_check_skips_binary_files(tmp_path):
    repo = tmp_path / "bin"
    repo.mkdir()
    git(repo, "init", "-q")
    (repo / "a.bin").write_bytes(b"\x00\x01" + USER_PATH.encode())
    git(repo, "add", "-A")
    assert check(repo).returncode == 0


def test_privacy_check_exceptions(tmp_path):
    allowed = {
        "renv.lock": OTHER_EMAIL,
        "reproduction/r/renv.lock": OTHER_EMAIL,
        "data/raw/2026-01-01/a.csv": OTHER_EMAIL,
        "tests/data/responses/a.csv": OTHER_EMAIL,
        "LICENSE": OTHER_EMAIL,
    }
    repo = make_repo(tmp_path / "ok", {k: v + "\n" for k, v in allowed.items()})
    assert check(repo).returncode == 0

    for i, rel in enumerate(["README.md", "src/a.py"]):
        bad = make_repo(tmp_path / f"bad{i}", {rel: OTHER_EMAIL + "\n"})
        assert check(bad).returncode == 1


def test_privacy_check_staged_only(tmp_path):
    repo = make_repo(tmp_path / "s", {"ok.txt": "fine\n"})
    git(repo, "commit", "-q", "-m", "init")
    (repo / "bad.txt").write_text(USER_PATH + "\n")
    assert check(repo, "--staged").returncode == 0
    git(repo, "add", "bad.txt")
    result = check(repo, "--staged")
    assert result.returncode == 1
    assert "bad.txt:1" in result.stdout


@pytest.mark.parametrize(
    "message, ok",
    [
        ("chore: plain message", True),
        ("x\n\nCo-Authored-By: Someone <" + NOREPLY + ">", False),
        ("x\n\nco-authored-by: Someone", False),
        ("x\n\nGenerated " + "with a tool", False),
        ("fix: fixtures regenerated " + "with R 4.3.3", True),
        ("docs: generated " + "without seeds", True),
        ("x\n\nreach me at " + OTHER_EMAIL, False),
        ("x\n\nreach me at " + NOREPLY, True),
    ],
)
def test_privacy_check_git_log(tmp_path, message, ok):
    repo = make_repo(tmp_path / "log", {"a.txt": "fine\n"})
    git(repo, "commit", "-q", "-m", message)
    assert (check(repo, "--git-log").returncode == 0) is ok


def test_privacy_check_git_log_flags_author_email(tmp_path):
    repo = make_repo(tmp_path / "author", {"a.txt": "fine\n"})
    env = {**GIT_ENV, "GIT_AUTHOR_EMAIL": OTHER_EMAIL}
    subprocess.run(
        ["git", "-c", "commit.gpgsign=false", "commit", "-q", "-m", "m"],
        cwd=repo,
        env=env,
        check=True,
        capture_output=True,
    )
    assert check(repo, "--git-log").returncode == 1


def test_results_dir_override(monkeypatch, tmp_path):
    monkeypatch.delenv("CBDC_RESULTS_DIR", raising=False)
    assert paths.RESULTS == paths.REPO / "results"
    assert paths.PANEL == paths.REPO / "data" / "processed" / "panel.csv"
    monkeypatch.setenv("CBDC_RESULTS_DIR", str(tmp_path))
    assert paths.RESULTS == tmp_path
    assert paths.PANEL == tmp_path / "processed" / "panel.csv"
    assert paths.R_RECORD == paths.REPO / "results" / "thesis-as-published" / "r"
    assert paths.FIXTURES == paths.REPO / "tests" / "fixtures"


def test_offline_enforce_blocks_sockets(monkeypatch):
    monkeypatch.setattr(socket, "socket", socket.socket)  # restored on teardown
    monkeypatch.setenv("CBDC_OFFLINE", "1")
    offline.enforce()
    with pytest.raises(RuntimeError, match="offline"):
        socket.socket()


def test_offline_enforce_is_noop_when_unset(monkeypatch):
    monkeypatch.setattr(socket, "socket", socket.socket)
    before = socket.socket
    monkeypatch.delenv("CBDC_OFFLINE", raising=False)
    offline.enforce()
    assert socket.socket is before
