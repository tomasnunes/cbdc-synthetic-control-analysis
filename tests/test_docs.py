# SPDX-License-Identifier: GPL-2.0-only
"""The documentation: numbers that match the committed results tables and the
printed thesis, the README's structure, links that resolve, careful wording, a
valid citation file, the PDFs' rewritten metadata, and tracked files that point
only to public documents."""

from __future__ import annotations

import hashlib
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pikepdf
import pytest

from cbdc_scm import paths
from cbdc_scm.scm.simplex import simplex_lsq
from cbdc_scm.thesis import FIT_YEARS, TREATED, outcomes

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
SECTIONS = [  # the README's sections, in order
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
AS_PUBLISHED = "As published (2024): numerically degenerate specification"

# Thesis Appendix A (printed p. 33), as printed; "-" is a zero weight.
APPENDIX_A_W = {  # Table 1: synthetic control weights for The Bahamas
    "AG": "-",  # Antigua and Barbuda
    "BB": "-",  # Barbados
    "BZ": "0.1334",  # Belize
    "DM": "0.0880",  # Dominica
    "GD": "-",  # Grenada
    "KN": "0.2415",  # Saint Kitts and Nevis
    "VC": "0.0877",  # Saint Vincent and the Grenadines
    "LC": "-",  # Saint Lucia
    "MS": "-",  # Montserrat
    "AI": "-",  # Anguilla
    "TT": "-",  # Trinidad and Tobago
    "JM": "0.2931",  # Jamaica
    "FJ": "0.0724",  # Fiji
    "MU": "-",  # Mauritius
    "DO": "0.0839",  # Dominican Republic
}
APPENDIX_A_V = {  # Table 2: predictor weights for the deposit rate
    "PCPI_IX_CH_DM": "0.3033",  # Inflation Rate
    "FILR_PA_DM": "-",  # Lending Rate
    "FISR_PA_DM": "0.3115",  # Savings Rate
    "IR_SPREAD_DM": "0.0073",  # Interest Rate Spread
    "FITB_PA_DM": "0.3131",  # Treasury Bill Rate
    "BANK_PREM_RATE_DM": "0.0209",  # Credit Premium
    "FM2_CH_DM": "0.0035",  # Broad Money Growth
    "FM2_NGDP_DM": "0.0081",  # Broad Money to GDP ratio
    "FM2_RES_DM": "0.0323",  # Broad Money to Reserves ratio
}
THESIS_MSPE = "0.01069565"  # thesis p. 19

# The only places the docs may use the word: the thesis's own words, quoted.
ALLOWED_QUOTES = [
    (  # defence, slide 8
        '"In the short-term there is no significant indication that the Sand'
        ' Dollar had any noticeable impact on bank deposits in The Bahamas"'
    ),
    '"absence of a significant impact"',  # thesis p. 25
]

# Pointers to unpublished working notes and earlier private runs. The test
# skips the line that defines this pattern.
INTERNAL = re.compile(
    r"spec §|[Rr]uling R[0-9]|bake-?off|impl-a|workbench|\bthe plan\b|task8"
)
# A decision number used as a tag: in parentheses, or before a colon.
RULING_TAG = re.compile(r"\(R[0-9]{1,2}\)|\bR[0-9]{1,2}:")

# Fragility claims sit between these markers in the README and the notes.
FRAGILITY = re.compile(r"<!-- fragility -->(.*?)<!-- /fragility -->", re.DOTALL)
NUMBER = re.compile(r"-?\d*\.\d+")
LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)[^)]*\)")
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


def markdown_rows(markdown: str, header: str) -> list[list[str]]:
    """The cells of each body row of the table whose header line starts with
    ``header``."""
    lines = markdown.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(header))
    rows = []
    for line in lines[start + 2 :]:  # past the header and delimiter rows
        if not line.startswith("|"):
            break
        rows.append([cell.strip() for cell in line.strip().strip("|").split("|")])
    return rows


def tracked_text_files():
    """``(path, text)`` of each file git tracks, skipping binary files."""
    names = subprocess.run(
        ["git", "ls-files", "-z"], cwd=REPO, capture_output=True, check=True
    ).stdout.decode()
    for rel in filter(None, names.split("\0")):
        data = (REPO / rel).read_bytes()
        if b"\0" not in data:
            yield rel, data.decode(errors="replace")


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


def test_readme_2025_placebo_ranks_match_results():
    """Both 2025 placebo ranks, on the balanced pool and without TT."""
    update = " ".join(section(text(README), SECTIONS[1]).split())
    placebo = table("update/placebo_2025.csv").set_index("sample")
    for sample, decimals in [
        ("rebuilt_balanced", 4),
        ("rebuilt_balanced_without_TT", 3),
    ]:
        row = placebo.loc[sample]
        assert f"ranks {int(row['rank'])} of {int(row['n'])}" in update, sample
        assert f"p = {row['p']:.{decimals}f}" in update, sample


def test_launch_timing_matches_results():
    """The fit without 2020 in the README's launch-timing bullet, beside the
    lead's gap and rank, and in the methodology's setting."""
    row = table("robustness/launch_timing.csv").iloc[0]
    phrases = [
        f"{int(row['fit_start'])}-{int(row['fit_end'])}",
        f"{row['gap_2023']:.4f}",
        f"rank {int(row['rank'])} of {int(row['n'])}",
        f"p = {row['p']:.4f}",
        f"floor {row['p_floor']:.4f}",
    ]
    lead_gap = table("thesis-corrected/gaps.csv").set_index("year").loc[2023, "gap"]
    lead = table("thesis-corrected/placebo.csv").set_index("unit").loc[TREATED]
    limitations = section(text(README), "Limitations and the identifying assumption")
    bullet = next(b for b in limitations.split("\n- ") if b.startswith("**Launch"))
    methodology = text(DOCS / "methodology.md").split("\n\n")
    setting = next(p for p in methodology if p.startswith("**Setting.**"))
    for doc, passage, wanted in [
        ("README", bullet, [*phrases, f"{lead_gap:.4f}", f"rank {int(lead['rank'])}"]),
        ("methodology", setting, phrases),
    ]:
        passage = " ".join(passage.split())
        for phrase in wanted:
            assert phrase in passage, (doc, phrase)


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
    assert AS_PUBLISHED in notes  # the fragility table's caption

    # Anywhere in the two docs, a 4- or 8-decimal number within 1% of the
    # published loss_v or 2023 gap is that value at its printed precision.
    published = fragility.loc["published", ["loss_v", "gap_2023"]]
    for doc in (README, NOTES):
        mentions = 0
        for number in NUMBER.findall(text(doc)):
            if len(number.split(".")[1]) not in (4, 8):
                continue
            for value in published:
                if abs(float(number) / value - 1) < 0.01:
                    assert cited(number, value), (doc.name, number)
                    mentions += 1
        assert mentions, doc.name

    for doc in DOC_FILES:  # a scaling figure from an earlier run, never reproduced
        assert "0.0406" not in text(doc), doc.name


def test_thesis_appendix_a():
    """The as-published tables round to the weights printed in the thesis."""
    for name, key_column, column, printed in [
        ("weights", "unit", "weight", APPENDIX_A_W),
        ("v_weights", "predictor", "v", APPENDIX_A_V),
    ]:
        frame = table(f"thesis-as-published/{name}.csv")
        values = frame.set_index(key_column)[column]
        assert list(values.index) == list(printed), name
        for key, shown in printed.items():
            if shown == "-":
                assert abs(values[key]) < 5e-5, (name, key)
            else:
                assert f"{values[key]:.4f}" == shown, (name, key)

    fragility = table("thesis-as-published/fragility.csv").set_index("variant")
    assert f"{fragility.loc['published', 'loss_v']:.8f}" == THESIS_MSPE


def test_donor_pool_table_in_docs():
    pools = table("thesis-corrected/donor_pools.csv")
    for doc in (README, NOTES):
        rows = markdown_rows(text(doc), "| Donor pool")
        assert len(rows) == len(pools), doc.name
        for cells, pool in zip(rows, pools.itertuples()):
            _, donors, mspe, gap, rank, p, floor = cells
            assert int(donors) == pool.donors, (doc.name, cells)
            assert rank == f"{pool.rank} of {pool.n}", (doc.name, cells)
            for number, value in [
                (mspe, pool.pre_mspe),
                (gap.removeprefix("+"), pool.gap_end),
                (p, pool.p),
                (floor, pool.p_floor),
            ]:
                assert cited(number, value), (doc.name, cells)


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
    significant): apart from two quotations of the thesis, the word does not
    appear at all."""
    for doc in DOC_FILES:
        words = " ".join(text(doc).split())
        for quote in ALLOWED_QUOTES:
            words = words.replace(quote, "")
        assert "significan" not in words.lower(), doc.name


def test_full_sample_demeaning_figure():
    """The replication notes' warning: demeaning by the 2010-2023 mean lets the
    post-treatment years set the level, and shrinks the lead's 2023 gap."""
    Y = outcomes(pd.read_csv(paths.THESIS_CSV))
    Y = Y - Y.loc[2010:2023].mean()
    donors = [unit for unit in Y.columns if unit != TREATED]
    fit_years = list(FIT_YEARS)
    fit = simplex_lsq(
        Y.loc[fit_years, donors].to_numpy(), Y.loc[fit_years, TREATED].to_numpy()
    )
    gap = Y.loc[2023, TREATED] - Y.loc[2023, donors].to_numpy() @ fit.w
    lead = table("thesis-corrected/gaps.csv").set_index("year").loc[2023, "gap"]
    shrink = 1 - gap / lead

    assert gap == pytest.approx(-0.586, abs=1e-3)
    assert shrink == pytest.approx(0.427, abs=5e-4)
    notes = " ".join(text(NOTES).split())
    cite = "test_full_sample_demeaning_figure"
    for phrase in [f"by {shrink:.0%}", f"about {gap:.2f}", cite]:
        assert phrase in notes, phrase


def test_no_internal_references():
    """Tracked files point only to public documents: no section or decision
    numbers from unpublished working notes, and no names of earlier private
    runs."""
    if not (REPO / ".git").exists():
        pytest.skip("needs a git checkout")
    found = []
    for rel, content in tracked_text_files():
        for lineno, line in enumerate(content.splitlines(), start=1):
            if INTERNAL.pattern in line:
                continue
            if INTERNAL.search(line) or RULING_TAG.search(line):
                found.append(f"{rel}:{lineno}: {line.strip()}")
    assert not found, "\n".join(found)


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
    """The bridge check names every unit whose interest rate is revised in 2023
    or missing from the rebuilt panel, and those deposit rates (the lead's
    outcome) fall on zero-weight donors."""
    bridge = table("update/bridge.csv")
    rates = bridge["variable"].isin(["FIDR_PA", "FILR_PA", "FISR_PA", "FITB_PA"])
    flagged = bridge["flag"].str.contains("revised_2023|missing_in_rebuilt", na=False)
    revised = bridge[rates & flagged]
    assert "BB" in revised.loc[revised["variable"] == "FIDR_PA", "code"].tolist()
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
