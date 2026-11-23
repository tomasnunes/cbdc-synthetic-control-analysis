# SPDX-License-Identifier: GPL-2.0-only
"""The thesis design: the treated unit, the years and the donor groups.

The analyses and the tests take these from here, so they cannot drift apart.
"""

from __future__ import annotations

import pandas as pd

TREATED = "BS"
FIT_YEARS = range(2010, 2021)
POST_YEARS = range(2021, 2024)
FAKE_YEARS = (2016, 2017)
"""The fake treatment years of the in-time placebos."""

ECCU = ["AG", "DM", "GD", "KN", "VC", "LC", "MS", "AI"]
"""The 8 ECCU members among the donors, which share DCash."""
JAMDEX = ["JM"]
"""Jamaica, which issued JAM-DEX."""
CBDC_DONORS = [*ECCU, *JAMDEX]
"""The donors that launched a digital currency in the post-period."""


def outcomes(frame: pd.DataFrame) -> pd.DataFrame:
    """The deposit rate ``FIDR_PA`` of a thesis-format frame (such as the
    thesis CSV) as years x units."""
    return frame.pivot(index="year", columns="country", values="FIDR_PA")
