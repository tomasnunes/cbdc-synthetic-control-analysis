# SPDX-License-Identifier: GPL-2.0-only
"""The documentation: numbers that match the committed results tables, the
README's structure, links that resolve, careful wording, a valid citation file
and the PDFs' rewritten metadata."""

from __future__ import annotations

import hashlib
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pikepdf

from cbdc_scm import paths

REPO = paths.REPO
RESULTS = REPO / "results"  # the committed tables, never CBDC_RESULTS_DIR
README = REPO / "README.md"
DOCS = REPO / "docs"
NOTES = DOCS / "replication-notes.md"
DOC_FILES = [
    README,
    DOCS / "methodology.md",
    NOTES,
    DOCS / "data.md",
    DOCS / "background.md",
]
SECTIONS = [  # spec §7, README items 3-10
    "The question, the method and the result",
    "What happened next (2024)",
    "Replication notes, in brief",
    "Robustness at a glance",
    "Why it might look like this",
    "Limitations and the identifying assumption",
    "Reproduce",
    "Repo map",
    "Citation",
    "Acknowledgements",
    "Licences",
]
PDFS = {  # name: (title, pages)
    "thesis.pdf": (
        (
            "On Central Bank Digital Currencies: What Can We Learn from the Recent"
            " Experience of The Bahamas?"
        ),
        36,
    ),
    "defense-slides.pdf": ("On the Impact of Central Bank Digital Currencies", 10),
}
AUTHOR = "Tomás Nunes"

# Fragility claims sit between these markers in the README and the notes.
FRAGILITY = re.compile(r"<!-- fragility -->(.*?)<!-- /fragility -->", re.DOTALL)
NUMBER = re.compile(r"-?\d*\.\d+")
LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)[^)]*\)")
QUOTED = re.compile(r"[\"“][^\"”]*[\"”]")
SHA256 = re.compile(r"\b[0-9a-f]{64}\b")


def text(path: Path) -> str:
    """The file's text, with the typographic minus written as a hyphen."""
    return path.read_text(encoding="utf-8").replace("−", "-")


def table(rel: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / rel)


def section(markdown: str, heading: str) -> str:
    """The text under ``## heading``, up to the next ``## `` heading."""
    marker = f"\n## {heading}\n"
    assert marker in markdown, f"no section {heading!r}"
    return markdown.split(marker, 1)[1].split("\n## ", 1)[0]


def cited(number: str, value: float) -> bool:
    """``number`` is ``value`` rounded to as many decimals as it shows."""
    return f"{value:.{len(number.split('.')[1])}f}" == number


def test_readme_numbers_match_results():
    readme = text(README)
    gap_2023 = table("thesis-corrected/gaps.csv").set_index("year").loc[2023, "gap"]
    bs = table("thesis-corrected/placebo.csv").set_index("unit").loc["BS"]
    rank, n = int(bs["rank"]), int(bs["n"])
    gap_2024 = table("update/gaps.csv").set_index("year").loc[2024, "gap"]

    result = section(readme, SECTIONS[0])
    for phrase in [
        f"{gap_2023:.4f}",
        f"rank {rank} of {n}",
        f"p = {bs['p']:.3f}",
        f"N = {n}",
        f"floor 1/{n} = {bs['p_floor']:.4f}",
    ]:
        assert phrase in result, phrase
    assert f"{gap_2024:.4f}" in section(readme, SECTIONS[1])


def test_fragility_claims_match_fixture():
    fragility = table("thesis-as-published/fragility.csv").set_index("variant")
    every = [*fragility["loss_v"], *fragility["gap_2023"]]
    for doc in (README, NOTES):
        blocks = FRAGILITY.findall(text(doc))
        assert blocks, f"{doc.name} has no fragility block"
        for line in "\n".join(blocks).splitlines():
            named = [v for v in fragility.index if f"`{v}`" in line]
            allowed = every
            if named:  # a table row: its numbers must be that variant's
                allowed = list(fragility.loc[named[0], ["loss_v", "gap_2023"]])
            for number in NUMBER.findall(line):
                assert any(cited(number, v) for v in allowed), (doc.name, line)

    notes = "\n".join(FRAGILITY.findall(text(NOTES)))
    assert all(f"`{variant}`" in notes for variant in fragility.index)
    for doc in DOC_FILES:  # ruling R16: the bake-off's scaling figure
        assert "0.0406" not in text(doc), doc.name


def test_in_time_placebo_reported():
    in_time = table("thesis-corrected/in_time.csv").set_index("fake_year")
    fake = [f"{in_time.loc[year, 'max_abs_gap']:.2f}" for year in (2016, 2017)]
    real = table("thesis-corrected/gaps.csv").set_index("year").loc[2023, "gap"]
    robustness = section(text(README), "Robustness at a glance")
    wanted = [*fake, f"{real:.2f}", "2016", "2017"]
    assert any(
        "in-time" in paragraph.lower() and all(w in paragraph for w in wanted)
        for paragraph in robustness.split("\n\n")
    )


def test_readme_sections_in_order():
    readme = text(README)
    assert re.findall(r"^## (.+)$", readme, re.MULTILINE) == SECTIONS
    head = readme.split("\n## ", 1)[0]  # items 1-2: title, callout, figure
    assert head.startswith("# ")
    assert "Arrived from the thesis?" in head
    assert "](results/thesis-as-published/)" in head
    assert re.search(r"!\[[^\]]+\]\(results/update/path_and_gap\.svg\)", head)


def test_relative_links_resolve():
    for doc in DOC_FILES:
        for target in LINK.findall(text(doc)):
            if re.match(r"[a-z]+:", target) or target.startswith("#"):
                continue
            path = (doc.parent / target.split("#")[0]).resolve()
            assert path.exists() and REPO in path.parents, (doc.name, target)


def test_no_significant_wording():
    """Stricter than the rule it guards (never call the Bahamas gap or its p
    significant): outside quotation marks the word does not appear at all."""
    for doc in DOC_FILES:
        unquoted = QUOTED.sub("", text(doc))
        assert not re.search(r"significan", unquoted, re.IGNORECASE), doc.name


def test_citation_cff_valid():
    cff = REPO / "CITATION.cff"
    cffconvert = Path(sys.executable).with_name("cffconvert")
    result = subprocess.run(
        [str(cffconvert), "--validate", "-i", str(cff)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "type: thesis" in cff.read_text(encoding="utf-8")


def test_bridge_revisions_named():
    """The bridge check names every unit whose 2023 interest rate is revised,
    and the revised deposit rates (the lead's outcome) fall on zero-weight donors."""
    bridge = table("update/bridge.csv")
    rates = bridge["variable"].isin(["FIDR_PA", "FILR_PA", "FISR_PA", "FITB_PA"])
    revised = bridge[rates & bridge["flag"].str.contains("revised_2023", na=False)]
    panel = pd.read_csv(REPO / "data" / "processed" / "panel.csv")
    country = panel.groupby("code")["country"].first()
    bridge_check = " ".join(section(text(DOCS / "data.md"), "The bridge check").split())
    for code in revised["code"].unique():
        assert country[code] in bridge_check, country[code]

    weight = table("thesis-corrected/weights.csv").set_index("unit")["weight"]
    deposit = revised.loc[revised["variable"] == "FIDR_PA", "code"]
    assert (weight[deposit] == 0).all()


def test_pdf_metadata():
    data_md = text(DOCS / "data.md")
    for name, (title, pages) in PDFS.items():
        path = DOCS / name
        with pikepdf.open(path) as pdf:
            assert len(pdf.pages) == pages
            assert str(pdf.docinfo["/Title"]) == title
            assert str(pdf.docinfo["/Author"]) == AUTHOR
            assert "/Producer" not in pdf.docinfo
            xmp = pdf.open_metadata()
            assert xmp.get("dc:title") == title
            assert xmp.get("dc:creator") == [AUTHOR]
            assert "pdf:Producer" not in xmp

        # One line names the file with both checksums: the original's and this copy's.
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        line = next(line for line in data_md.splitlines() if digest in line)
        assert name in line
        assert len([h for h in SHA256.findall(line) if h != digest]) == 1
