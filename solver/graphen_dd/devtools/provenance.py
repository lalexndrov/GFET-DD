"""Provenance information recorded in every report and result file (TDD 6.1, item 6)."""

from __future__ import annotations

import importlib
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

TRACKED_PACKAGES = ("numpy", "scipy", "matplotlib", "numba", "sympy", "yaml", "mpi4py", "h5py", "meshio", "pydantic", "gmsh")


def git_info(repo: Path = REPO_ROOT) -> dict[str, str]:
    """Git SHA of the solver repository and a dirty flag ('no commits' before the first commit)."""
    def run(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, timeout=10).stdout.strip()

    try:
        sha = run("rev-parse", "--short=12", "HEAD")
        dirty = bool(run("status", "--porcelain"))
    except (OSError, subprocess.SubprocessError):
        return {"sha": "unknown (git unavailable)", "dirty": "unknown"}
    if not sha or sha == "HEAD":
        return {"sha": "no commits", "dirty": "yes"}
    return {"sha": sha, "dirty": "yes" if dirty else "no"}


def package_versions(names=TRACKED_PACKAGES) -> dict[str, str]:
    """Installed versions of the tracked packages ('not installed' otherwise)."""
    out = {}
    for name in names:
        try:
            mod = importlib.import_module(name)
            out[name if name != "yaml" else "pyyaml"] = getattr(mod, "__version__", "unknown")
        except ImportError:
            out[name if name != "yaml" else "pyyaml"] = "not installed"
    return out


def collect() -> dict:
    """Full provenance record."""
    from graphen_dd import __version__
    from graphen_dd.parallel.mpi import mpi_library_version, size

    return {
        "graphen_dd": __version__,
        "git": git_info(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": package_versions(),
        "mpi": {"library": mpi_library_version(), "ranks": size()},
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
    }
