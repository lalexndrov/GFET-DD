"""Project logging: one configuration point, rank-aware prefixes under MPI."""

from __future__ import annotations

import logging
import os

_CONFIGURED = False


def get_logger(name: str = "graphen_dd") -> logging.Logger:
    """Return a module logger; configures the root 'graphen_dd' logger on first use.

    The level is taken from the environment variable GRAPHEN_DD_LOGLEVEL (default INFO).
    Under MPI every record carries the rank, e.g. '[r1] graphen_dd.core: ...'.
    """
    global _CONFIGURED
    if not _CONFIGURED:
        from graphen_dd.parallel.mpi import rank, size

        root = logging.getLogger("graphen_dd")
        root.setLevel(os.environ.get("GRAPHEN_DD_LOGLEVEL", "INFO").upper())
        handler = logging.StreamHandler()
        prefix = f"[r{rank()}] " if size() > 1 else ""
        handler.setFormatter(logging.Formatter(f"%(asctime)s {prefix}%(levelname)s %(name)s: %(message)s", "%H:%M:%S"))
        root.addHandler(handler)
        root.propagate = False
        _CONFIGURED = True
    return logging.getLogger(name)
