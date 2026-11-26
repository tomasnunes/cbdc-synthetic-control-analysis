#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Fail when tracked files or git history leak local paths or e-mail addresses.

Usage: privacy_check.py [--root DIR] [--staged] [--git-log]

Scans tracked files (or the staged ones with --staged) for local absolute
paths and e-mail addresses. --git-log also scans every commit's author,
committer and message, where GitHub's noreply addresses are accepted, and
rejects co-author and generated-with trailers. Exits 1 and prints
``file:line: reason`` for each match.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath

NOREPLY = "17837309+tomasnunes@users.noreply.github.com"

# Patterns are assembled from pieces so this file does not match itself.
PATH_PATTERNS = {
    "local home path": re.compile("/" + "Users/"),
    "private tmp path": re.compile("/private" + "/tmp"),
    "path-mangled home dir": re.compile("-" + "Users" + "-"),
}
# The last domain label is letters only, so version pins (pkg@1.2.3) do not match.
EMAIL = re.compile(
    r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}\b"
)
# Accepted in git history: any GitHub user's noreply address, and the committer
# of commits made in GitHub's web UI.
GITHUB_ADDRESS = re.compile(
    r"[A-Za-z0-9._%+\-]+@users\.noreply\.github\.com\b|\bnoreply@github\.com\b"
)
ATTRIBUTION = {
    "co-author trailer": re.compile(
        r"^\s*co-authored-by:", re.IGNORECASE | re.MULTILINE
    ),
    "generated-with line": re.compile(
        r"^\W*generated with\b", re.IGNORECASE | re.MULTILINE
    ),
}


def email_allowed(rel: str) -> bool:
    """Third-party addresses are tolerated only in these files."""
    path = PurePosixPath(rel)
    prefixes = ("data/raw/", "tests/data/responses/")
    return (
        path.name == "renv.lock"
        or path.name.startswith("LICENSE")
        or rel.startswith(prefixes)
    )


def scan_text(label: str, text: str, allow_emails: bool) -> list[str]:
    found = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        for reason, pattern in PATH_PATTERNS.items():
            if pattern.search(line):
                found.append(f"{label}:{lineno}: {reason}")
        if not allow_emails:
            for match in EMAIL.findall(line.replace(NOREPLY, "")):
                found.append(f"{label}:{lineno}: e-mail address {match}")
    return found


def git(root: Path, *args: str) -> bytes:
    return subprocess.run(
        ["git", *args], cwd=root, check=True, capture_output=True
    ).stdout


def scan_files(root: Path, staged: bool) -> list[str]:
    if staged:
        names = git(root, "diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z")
    else:
        names = git(root, "ls-files", "-z")
    found = []
    for rel in filter(None, names.decode().split("\0")):
        if not staged and not (root / rel).is_file():
            continue  # deleted in the working tree, or a broken symlink
        data = git(root, "show", f":{rel}") if staged else (root / rel).read_bytes()
        if b"\0" in data:
            continue
        found += scan_text(rel, data.decode(errors="replace"), email_allowed(rel))
    return found


def scan_log(root: Path) -> list[str]:
    found = []
    shas = git(root, "log", "--format=%H").decode().split()
    for sha in shas:
        header = git(root, "log", "-1", "--format=%an <%ae>%n%cn <%ce>", sha).decode()
        message = git(root, "log", "-1", "--format=%B", sha).decode()
        header = GITHUB_ADDRESS.sub("", header)
        message = GITHUB_ADDRESS.sub("", message)
        label = f"commit {sha[:10]}"
        found += scan_text(label + " author", header, allow_emails=False)
        found += scan_text(label, message, allow_emails=False)
        for reason, pattern in ATTRIBUTION.items():
            if pattern.search(message):
                found.append(f"{label}: {reason}")
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--staged", action="store_true", help="scan staged files only")
    parser.add_argument(
        "--git-log", action="store_true", help="also scan commit history"
    )
    args = parser.parse_args(argv)

    problems = scan_files(args.root, args.staged)
    if args.git_log:
        problems += scan_log(args.root)
    for problem in problems:
        print(problem)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
