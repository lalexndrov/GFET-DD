"""Shared pytest fixtures and helpers for the GRAPHEN-DD solver test suite."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pytest

SOLVER_ROOT = Path(__file__).resolve().parents[1]


def find_mpiexec() -> str | None:
    """mpiexec on PATH or the one shipped with the impi-rt wheel inside the venv."""
    exe = shutil.which("mpiexec")
    if exe:
        return exe
    cand = Path(sys.prefix) / "Library" / "bin" / "mpiexec.exe"
    return str(cand) if cand.exists() else None


@pytest.fixture(scope="session")
def mpiexec() -> str:
    exe = find_mpiexec()
    if exe is None or os.environ.get("GRAPHEN_DD_NO_MPI"):
        pytest.skip("no mpiexec available")
    return exe


@pytest.fixture(scope="session")
def solver_env() -> dict[str, str]:
    """Environment for subprocesses that must import graphen_dd from this checkout."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SOLVER_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    return env
