# SPDX-License-Identifier: GPL-2.0-only
"""Helpers shared by the test modules.

They are fixtures because a test module cannot import them from here:
``tests/synth_r/conftest.py`` is also imported as ``conftest``.
"""

from __future__ import annotations

import importlib.util
import socket
from types import ModuleType

import pytest

from cbdc_scm import paths
from cbdc_scm.scm import hexio


def _load_analysis(name: str) -> ModuleType:
    path = paths.REPO / "analysis" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"analysis_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def load_fixture():
    """``load_fixture(name)``: ``tests/fixtures/<name>.json``, read by hexio."""

    def load(name: str) -> dict:
        return hexio.load(paths.FIXTURES / f"{name}.json")

    return load


@pytest.fixture(scope="session")
def load_analysis():
    """``load_analysis(name)``: ``analysis/<name>.py``, loaded by path."""
    return _load_analysis


@pytest.fixture(scope="session")
def run_offline():
    """``run_offline(names, results_dir)``: ``main(results_dir)`` of each
    ``analysis/<name>.py`` in turn, with ``CBDC_OFFLINE=1``."""

    def run(names: list[str], results_dir) -> None:
        with pytest.MonkeyPatch.context() as mp:
            mp.setenv("CBDC_OFFLINE", "1")
            mp.setattr(socket, "socket", socket.socket)  # undo offline.enforce() after
            for name in names:
                _load_analysis(name).main(results_dir=results_dir)

    return run
