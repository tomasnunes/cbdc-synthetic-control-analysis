# SPDX-License-Identifier: GPL-2.0-only
"""One figure style for every analysis.

Static figures on a light surface: the treated unit in the first categorical
colour (blue), its synthetic and the donors that ran a CBDC in the second
(orange), placebos and other context in grey; 1.5 pt lines, solid hairline
gridlines, no top or right spine. Every figure function takes ``label`` and
draws it as a subtitle under the title.

Build and save figures inside :func:`style`. :func:`save` writes the same bytes
on every run on one machine: it fixes ``svg.hashsalt`` while it saves, and
leaves out the SVG date and the PNG software tag.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.patches import Patch

__all__ = ["donor_pools", "loo", "path_and_gap", "placebos", "save", "style"]

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
BLUE = "#2a78d6"
ORANGE = "#eb6834"
CONTEXT = AXIS

OUTCOME = "Deposit rate, demeaned (pp)"
GAP = "Gap (pp)"

RC = {
    "svg.hashsalt": "cbdc-scm",
    "svg.fonttype": "path",
    "font.family": "DejaVu Sans",  # ships with matplotlib, so every machine draws the same glyphs
    "font.size": 9,
    "text.color": INK,
    "figure.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "figure.dpi": 200,  # the layout is fixed at this dpi before saving
    "savefig.dpi": 200,
    "axes.facecolor": SURFACE,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "axes.labelcolor": INK_SECONDARY,
    "axes.labelsize": 8.5,
    "axes.titlesize": 9,
    "axes.titlelocation": "left",
    "axes.titlecolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.axisbelow": True,
    "axes.formatter.useoffset": False,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "grid.linestyle": "-",
    "xtick.color": AXIS,
    "ytick.color": AXIS,
    "xtick.labelcolor": INK_SECONDARY,
    "ytick.labelcolor": INK_SECONDARY,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "ytick.major.size": 0,
    "lines.linewidth": 1.5,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
    "legend.frameon": False,
    "legend.fontsize": 8,
    "legend.labelcolor": INK_SECONDARY,
}


@contextmanager
def style() -> Iterator[None]:
    """The figure style as a ``matplotlib.rc_context``."""
    with mpl.rc_context(RC):
        yield


def save(fig: Figure, directory: Path, name: str) -> None:
    """Write ``fig`` as ``<name>.png`` and ``<name>.svg``, without a date or a
    software tag, so the bytes do not change between runs.

    The constrained layout is run once and its axes boxes kept, rounded to
    1e-6 of the figure: its solver varies in the last bits from one call to
    the next, and the SVG's clip-path ids hash the exact boxes.
    """
    fig.draw_without_rendering()
    fig.set_layout_engine("none")
    for ax in fig.axes:
        ax.set_position(np.round(ax.get_position().bounds, 6))
    with mpl.rc_context({"svg.hashsalt": RC["svg.hashsalt"]}):
        fig.savefig(directory / f"{name}.png", metadata={"Software": None})
        fig.savefig(directory / f"{name}.svg", metadata={"Date": None})


def _figure(width, height, title, label, note=None, **subplots):
    """A figure with ``title``, ``label`` and ``note`` stacked in a header band
    above a ``width`` x ``height`` inch plot area; returns it and its axes."""
    lines = [line for line in (label, note) if line]
    header = 0.32 + 0.2 * len(lines)
    total = height + header
    fig = Figure(figsize=(width, total))
    fig.set_layout_engine(ConstrainedLayoutEngine(rect=(0, 0, 1, height / total)))
    left = 0.1 / width
    fig.text(left, 1 - 0.1 / total, title, va="top", fontsize=11, fontweight="bold")
    for i, line in enumerate(lines):
        y = 1 - (0.36 + 0.2 * i) / total
        fig.text(left, y, line, va="top", fontsize=9, color=INK_SECONDARY)
    return fig, fig.subplots(**subplots)


def _years(ax, years, step=2, room=0.5):
    """Year ticks every ``step`` years, with ``room`` years of space after the last."""
    first, last = int(years[0]), int(years[-1])
    ax.set_xticks(range(first, last + 1, step))
    ax.set_xlim(first - 0.5, last + room)


def _post_marker(ax, post_start, text=True):
    """A hairline between the fit and post periods."""
    ax.axvline(post_start - 0.5, color=AXIS, linewidth=0.8, zorder=1)
    if text:
        ax.text(
            post_start - 0.35,
            0.98,
            "post-period",
            transform=ax.get_xaxis_transform(),
            va="top",
            fontsize=8,
            color=MUTED,
        )


def _zero(ax, vertical=False):
    line = ax.axvline if vertical else ax.axhline
    line(0, color=AXIS, linewidth=0.8, zorder=1)


def _signed(value: float) -> str:
    """``value`` to 2 decimals with its sign, the minus as on the axes."""
    return f"{value:+.2f}".replace("-", "\u2212")


def _end_label(ax, series: pd.Series, text: str):
    """``text`` just right of the last point of ``series``."""
    ax.annotate(
        text,
        (series.index[-1], series.iloc[-1]),
        xytext=(5, 0),
        textcoords="offset points",
        va="center",
        fontsize=8,
        color=INK_SECONDARY,
    )


def path_and_gap(
    gaps: pd.DataFrame,
    post_start: int,
    *,
    label: str | None = None,
    treated_name: str = "Bahamas",
) -> Figure:
    """The treated unit and its synthetic (top) and the gap between them (bottom).

    ``gaps`` is indexed by year with columns ``treated``, ``synthetic`` and
    ``gap``; ``post_start`` is the first post-period year.
    """
    fig, (top, bottom) = _figure(
        7,
        4.8,
        f"{treated_name}: deposit rate and its synthetic control",
        label,
        nrows=2,
        sharex=True,
        height_ratios=[3, 2],
    )
    top.plot(gaps.index, gaps["treated"], color=BLUE, label=treated_name)
    top.plot(gaps.index, gaps["synthetic"], color=ORANGE, label="Synthetic")
    _end_label(top, gaps["treated"], treated_name)
    _end_label(top, gaps["synthetic"], "Synthetic")
    top.set_ylabel(OUTCOME)
    top.legend(loc="lower left")

    bottom.plot(gaps.index, gaps["gap"], color=BLUE)
    _zero(bottom)
    end = gaps["gap"]
    _end_label(bottom, end, f"{_signed(end.iloc[-1])} in {end.index[-1]}")
    bottom.set_ylabel(GAP)
    bottom.set_title(f"Gap: {treated_name} minus synthetic")
    for ax in (top, bottom):
        _post_marker(ax, post_start, text=ax is top)
        _years(ax, gaps.index, room=2.2)
    return fig


def placebos(
    gaps: pd.DataFrame,
    ranking: pd.DataFrame,
    treated: str,
    post_start: int,
    *,
    label: str | None = None,
    treated_name: str = "Bahamas",
) -> Figure:
    """The treated unit's gap against every placebo's.

    ``gaps`` is years x units; ``ranking`` is indexed by unit with the
    columns ``rank``, ``n``, ``p`` and ``p_floor``. The note gives the treated
    unit's rank with N and the floor of p.
    """
    r = ranking.loc[treated]
    n = int(r["n"])
    note = (
        f"Post/pre RMSPE ratio: {treated_name} ranks {int(r['rank'])} of N = {n}, "
        f"p = {r['p']:.3g}; with N = {n}, p cannot fall below {r['p_floor']:.3g}"
    )
    fig, ax = _figure(7, 3.8, "Placebo gaps: each unit treated in turn", label, note)
    others = [u for u in gaps.columns if u != treated]
    for i, unit in enumerate(others):
        ax.plot(
            gaps.index,
            gaps[unit],
            color=CONTEXT,
            linewidth=0.8,
            label=f"Placebos ({len(others)} units)" if i == 0 else None,
        )
    ax.plot(gaps.index, gaps[treated], color=BLUE, label=treated_name)
    _end_label(ax, gaps[treated], treated_name)
    _zero(ax)
    _post_marker(ax, post_start)
    _years(ax, gaps.index, room=1.8)
    ax.set_ylabel(GAP)
    ax.legend(loc="upper left")
    return fig


def loo(
    main_gap: pd.Series,
    loo_gaps: Mapping[str, pd.Series],
    post_start: int,
    *,
    label: str | None = None,
) -> Figure:
    """One panel per dropped donor: the gap without it against the gap with
    every donor. ``loo_gaps`` maps each dropped donor to its gap path."""
    cols = 4
    rows = math.ceil((len(loo_gaps) + 1) / cols)  # one cell is kept for the legend
    fig, axes = _figure(
        7.5,
        1.9 * rows,
        "Leave-one-out: the gap without each donor with non-negligible weight",
        label,
        nrows=rows,
        ncols=cols,
        sharex=True,
        sharey=True,
    )
    cells = np.ravel(axes)
    for ax, (donor, gap) in zip(cells, loo_gaps.items(), strict=False):
        ax.plot(main_gap.index, main_gap, color=CONTEXT, label="All donors")
        ax.plot(gap.index, gap, color=BLUE, label="Without the donor named")
        _end_label(ax, gap, _signed(gap.iloc[-1]))
        _zero(ax)
        _post_marker(ax, post_start, text=False)
        _years(ax, gap.index, step=4, room=3.5)
        ax.set_title(f"Without {donor}")
    for i, ax in enumerate(cells[: len(loo_gaps)]):
        if ax.get_subplotspec().is_first_col():
            ax.set_ylabel(GAP)
        if i + cols >= len(loo_gaps):  # the cell below is empty or the legend's
            ax.tick_params(labelbottom=True)
    for ax in cells[len(loo_gaps) :]:
        ax.set_axis_off()
    cells[len(loo_gaps)].legend(*cells[0].get_legend_handles_labels(), loc="center")
    return fig


def donor_pools(
    weights: pd.Series,
    cbdc_donors: Collection[str],
    pools: pd.DataFrame | None = None,
    *,
    label: str | None = None,
    min_weight: float = 1e-3,
) -> Figure:
    """Donor weights, the donors that ran a CBDC in the post-period in orange;
    with ``pools``, the last post-year gap of each donor pool beside them.

    ``weights`` is indexed by donor. ``pools`` is indexed by the pool's
    description, in display order, with the columns ``donors``, ``gap_end``,
    ``rank``, ``n``, ``p`` and ``p_floor``.
    """
    share = weights[weights.index.isin(cbdc_donors)].sum()
    title = f"Donor pool: {share:.0%} of the weight is on donors that ran a CBDC"
    if pools is None:
        fig, ax = _figure(6.5, 3, title, label)
        axes = [ax]
    else:
        fig, axes = _figure(9, 3, title, label, ncols=2, width_ratios=[1, 1.3])

    shown = weights[weights > min_weight].sort_values()
    ax = axes[0]
    colors = [ORANGE if d in cbdc_donors else BLUE for d in shown.index]
    ax.barh(shown.index, shown, height=0.6, color=colors)
    for donor, w in shown.items():
        ax.annotate(
            f"{w:.2f}",
            (w, donor),
            xytext=(3, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=INK_SECONDARY,
        )
    ax.set_xlim(0, shown.max() * 1.2)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_title(f"Weight per donor (weights up to {min_weight:g} not shown)")
    ax.legend(
        handles=[
            Patch(color=ORANGE, label="Ran a CBDC"),
            Patch(color=BLUE, label="Other donors"),
        ],
        loc="lower right",
    )

    if pools is not None:
        _pool_gaps(axes[1], pools)
    return fig


def _pool_gaps(ax, pools: pd.DataFrame) -> None:
    rows = pools.iloc[::-1]  # the first pool on top
    names = [
        f"{name}\n{r['donors']:.0f} donors; rank {r['rank']:.0f} of {r['n']:.0f}, "
        f"p = {r['p']:.3g}, floor {r['p_floor']:.3g}"
        for name, r in rows.iterrows()
    ]
    ax.barh(names, rows["gap_end"], height=0.6, color=BLUE)
    for name, gap in zip(names, rows["gap_end"], strict=True):
        ax.annotate(
            _signed(gap),
            (gap, name),
            xytext=(3 if gap >= 0 else -3, 0),
            textcoords="offset points",
            ha="left" if gap >= 0 else "right",
            va="center",
            fontsize=8,
            color=INK_SECONDARY,
        )
    low, high = min(rows["gap_end"].min(), 0), max(rows["gap_end"].max(), 0)
    pad = 0.18 * (high - low)
    ax.set_xlim(low - pad, high + pad)
    _zero(ax, vertical=True)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.tick_params(axis="y", labelsize=7.5)
    ax.set_title("Gap in the last post year, by donor pool")
    ax.set_xlabel(GAP)
