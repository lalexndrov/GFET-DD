"""Step 00: MPI layer (serial fallback and a 2-rank run through mpiexec)."""

from __future__ import annotations

import subprocess
import sys

import pytest

from graphen_dd.parallel import mpi

pytestmark = [pytest.mark.step00, pytest.mark.core]


def _sq(x):
    return x * x


def _fail_on_three(x):
    if x == 3:
        raise ValueError("boom")
    return x


def test_serial_comm_api():
    c = mpi.SerialComm()
    assert (c.Get_rank(), c.Get_size()) == (0, 1)
    assert c.bcast(5) == 5 and c.allgather(1) == [1] and c.allreduce(2) == 2


def test_parallel_map_in_process():
    assert mpi.parallel_map(_sq, range(10)) == [i * i for i in range(10)]


def test_parallel_map_reraises():
    with pytest.raises(RuntimeError, match="task 3 failed"):
        mpi.parallel_map(_fail_on_three, range(5), comm=mpi.SerialComm())


def test_local_indices_round_robin():
    class Fake(mpi.SerialComm):
        def __init__(self, r, s):
            self.r, self.s = r, s

        def Get_rank(self):
            return self.r

        def Get_size(self):
            return self.s

    parts = [list(mpi.local_indices(10, Fake(r, 3))) for r in range(3)]
    assert sorted(sum(parts, [])) == list(range(10))
    assert parts[1] == [1, 4, 7]


@pytest.mark.mpi
def test_parallel_map_two_ranks(mpiexec, solver_env):
    code = ("from graphen_dd.parallel.mpi import parallel_map, size, rank\n"
            "r = parallel_map(lambda x: x*x, range(10))\n"
            "print(f'RANK{rank()}/{size()}:', r)\n")
    out = subprocess.run([mpiexec, "-n", "2", sys.executable, "-c", code], capture_output=True, text=True,
                         timeout=120, env=solver_env).stdout
    lines = sorted(ln for ln in out.splitlines() if ln.startswith("RANK"))
    expected = str([i * i for i in range(10)])
    assert lines == [f"RANK0/2: {expected}", f"RANK1/2: {expected}"]
