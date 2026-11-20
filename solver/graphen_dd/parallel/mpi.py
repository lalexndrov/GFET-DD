"""Thin MPI layer with a transparent serial fallback.

Where MPI is used in GRAPHEN-DD (and where it is not):

* Justified: independent tasks with no shared state -- bias sweeps over separate operating
  points / branches, parameter and sensitivity sweeps, mesh-convergence ladders, verification
  campaigns, and (from step 12/13) distributed linear algebra through PETSc for 3D/2D meshes.
* Not used: inside one 2D/1D Newton solve (N ~ 1e5, a direct solve takes ~0.1 s; communication
  would dominate), and inside the vectorised kernels (thread-level Numba parallelism instead).

The module works without mpi4py installed; then every call degrades to the serial case.
"""

from __future__ import annotations

import os
from typing import Any, Callable, Iterable, Sequence


class SerialComm:
    """Minimal stand-in for ``mpi4py.MPI.Comm`` with one rank."""

    rank = 0
    size = 1

    def Get_rank(self) -> int:
        return 0

    def Get_size(self) -> int:
        return 1

    def bcast(self, obj: Any, root: int = 0) -> Any:
        return obj

    def gather(self, obj: Any, root: int = 0) -> list[Any]:
        return [obj]

    def allgather(self, obj: Any) -> list[Any]:
        return [obj]

    def allreduce(self, obj: Any, op: Any = None) -> Any:
        return obj

    def barrier(self) -> None:
        return None

    Barrier = barrier


_COMM = None


def mpi_available() -> bool:
    """True if mpi4py can be imported (an MPI runtime may still be absent)."""
    if os.environ.get("GRAPHEN_DD_NO_MPI"):
        return False
    try:
        import mpi4py  # noqa: F401
    except ImportError:
        return False
    return True


def get_comm():
    """Return COMM_WORLD (mpi4py) or a :class:`SerialComm` if MPI is unavailable."""
    global _COMM
    if _COMM is None:
        if mpi_available():
            try:
                from mpi4py import MPI

                _COMM = MPI.COMM_WORLD
            except Exception:  # MPI runtime missing or broken -> serial
                _COMM = SerialComm()
        else:
            _COMM = SerialComm()
    return _COMM


def rank() -> int:
    return get_comm().Get_rank()


def size() -> int:
    return get_comm().Get_size()


def is_root() -> bool:
    return rank() == 0


def mpi_library_version() -> str:
    """Version string of the MPI library, or 'serial (no MPI)'."""
    if not mpi_available():
        return "serial (no MPI)"
    try:
        from mpi4py import MPI

        return MPI.Get_library_version().strip().splitlines()[0]
    except Exception as exc:  # pragma: no cover - diagnostic only
        return f"unavailable ({exc})"


def local_indices(n_tasks: int, comm=None) -> range:
    """Round-robin task indices owned by this rank."""
    comm = comm or get_comm()
    return range(comm.Get_rank(), n_tasks, comm.Get_size())


def parallel_map(fn: Callable[[Any], Any], tasks: Sequence[Any] | Iterable[Any], comm=None) -> list[Any]:
    """Evaluate ``fn`` on independent tasks distributed round-robin over ranks.

    Returns the full, ordered result list on every rank.  Exceptions are re-raised on all
    ranks (tagged with the failing task index) so that no rank deadlocks.
    """
    comm = comm or get_comm()
    tasks = list(tasks)
    local: list[tuple[int, Any, str | None]] = []
    for i in local_indices(len(tasks), comm):
        try:
            local.append((i, fn(tasks[i]), None))
        except Exception as exc:  # collect and re-raise collectively
            local.append((i, None, f"{type(exc).__name__}: {exc}"))
    gathered = comm.allgather(local)
    results: list[Any] = [None] * len(tasks)
    errors = []
    for part in gathered:
        for i, res, err in part:
            results[i] = res
            if err is not None:
                errors.append((i, err))
    if errors:
        i, err = sorted(errors)[0]
        raise RuntimeError(f"parallel_map: task {i} failed: {err}")
    return results
