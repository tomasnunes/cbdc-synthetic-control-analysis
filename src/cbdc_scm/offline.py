# SPDX-License-Identifier: GPL-2.0-only
"""Network guard for analysis scripts.

pytest's ``--disable-socket`` does not reach subprocesses, so every analysis
``main()`` calls :func:`enforce` first. With ``CBDC_OFFLINE=1`` it replaces
``socket.socket`` with a function that raises.
"""

from __future__ import annotations

import os
import socket
from typing import NoReturn


def _blocked(*args: object, **kwargs: object) -> NoReturn:
    raise RuntimeError("offline: network access is disabled (CBDC_OFFLINE=1)")


def enforce() -> None:
    """Block socket creation when ``CBDC_OFFLINE=1``; otherwise do nothing."""
    if os.environ.get("CBDC_OFFLINE") == "1":
        socket.socket = _blocked  # type: ignore[assignment,misc]
