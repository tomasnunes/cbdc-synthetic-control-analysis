# SPDX-License-Identifier: GPL-2.0-only
"""Analysis 03: the thesis panel rebuilt from the committed raw snapshot.

Builds the tidy annual panel 2010-2025 from ``data/raw/<CURRENT>/`` with the
thesis formulas (spec §7, update details) and writes it to ``paths.PANEL``.
The bridge check against the frozen thesis CSV, variable by variable, goes to
``<results>/update/bridge.csv``.
"""

from __future__ import annotations

from pathlib import Path

from cbdc_scm import offline, paths
from cbdc_scm.data.panel import bridge, build_panel, current_snapshot
from cbdc_scm.tables import write_table


def main(results_dir: Path | None = None) -> None:
    offline.enforce()
    if results_dir is None:
        root, panel_csv = paths.RESULTS, paths.PANEL
    else:
        root = Path(results_dir)
        panel_csv = root / "processed" / "panel.csv"

    panel = build_panel(current_snapshot())
    panel_csv.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(panel_csv, index=False)

    out = root / "update"
    out.mkdir(parents=True, exist_ok=True)
    write_table(bridge(panel, paths.THESIS_CSV), out, "bridge")


if __name__ == "__main__":
    main()
