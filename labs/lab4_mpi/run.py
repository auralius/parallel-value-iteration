"""Compare two ways to communicate:  mpiexec -n 2 python run.py"""
import sys
from pathlib import Path

import numpy as np
from mpi4py import MPI
from numba import njit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import course_helpers as helpers

SCALES = [1, 3, 5]


@njit
def sweep_block(J, T, J_new):
    """Update the own rows of a block. Row 0 and the last row are halo rows.

    Returns True if anything changed.
    """
    nX, nY = T.shape
    changed = False
    for x in range(1, nX - 1):
        for y in range(nY):
            best = 2_000_000_000
            for ux in (-1, 0, 1):
                for uy in (-1, 0, 1):
                    xn = x + ux         # always inside, thanks to the halo rows
                    yn = y + uy
                    if yn < 0 or yn > nY - 1:
                        continue
                    cost = J[xn, yn] + T[xn, yn]
                    if cost < best:
                        best = cost
            J_new[x, y] = best
            if best != J[x, y]:
                changed = True
    return changed


def my_rows(nX, rank, size):
    return nX * rank // size, nX * (rank + 1) // size


def padded(T):
    """T with one extra row above and below. Outside the map, cells are "infinite"."""
    P = np.full((T.shape[0] + 2, T.shape[1]), helpers.BIG, dtype=np.int32)
    P[1:-1] = T
    return P


def solve_allgather(comm, T):
    """GIVEN: every rank sends its rows to ALL ranks and keeps a full copy of J."""
    rank, size = comm.Get_rank(), comm.Get_size()
    nX, nY = T.shape
    lo, hi = my_rows(nX, rank, size)
    counts = [(my_rows(nX, r, size)[1] - my_rows(nX, r, size)[0]) * nY for r in range(size)]
    P = padded(T)
    J = np.zeros_like(P)
    J_new = np.zeros_like(P)
    sweeps = 0
    while True:
        # block of my rows, plus one row on each side
        changed = sweep_block(J[lo:hi + 2], P[lo:hi + 2], J_new[lo:hi + 2])
        sweeps += 1
        comm.Allgatherv(J_new[lo + 1:hi + 1], [J[1:-1], counts])
        if not comm.allreduce(changed, op=MPI.LOR):
            return J[1:-1].copy(), sweeps


def solve_halo(comm, T, student):
    """Uses your two functions. Every rank keeps only its own rows and two halo rows."""
    rank, size = comm.Get_rank(), comm.Get_size()
    nX, nY = T.shape
    lo, hi = my_rows(nX, rank, size)
    up = rank - 1 if rank > 0 else MPI.PROC_NULL
    down = rank + 1 if rank < size - 1 else MPI.PROC_NULL
    P = padded(T)[lo:hi + 2].copy()
    J = np.zeros_like(P)
    J_new = np.zeros_like(P)
    sweeps = 0
    while True:
        student.exchange_halo(comm, J, up, down)
        changed = sweep_block(J, P, J_new)
        sweeps += 1
        J, J_new = J_new, J
        if student.everyone_is_done(comm, changed):
            break
        if sweeps > 20_000:
            raise RuntimeError("no convergence: check exchange_halo")
    # Collect the full answer once, at the end, so that it can be checked.
    return np.concatenate(comm.allgather(J[1:-1])), sweeps


def timed(comm, func, repeats=3):
    best = float("inf")
    for _ in range(repeats):
        comm.Barrier()                       # everybody starts together
        start = MPI.Wtime()
        result = func()
        seconds = comm.allreduce(MPI.Wtime() - start, op=MPI.MAX)  # slowest rank counts
        best = min(best, seconds)
    return best, result


def main():
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    student = helpers.load_student_module(__file__, "halo")
    small = np.zeros((4, 4), dtype=np.int32)
    sweep_block(small, small, small.copy())  # warm-up: compile first

    answer = None
    for scale in SCALES:
        T, target = helpers.load_map("bugtrap1", scale)
        nX, nY = T.shape
        correct = helpers.reference_cost(T, target) if rank == 0 else None
        # Bytes that one rank in the middle RECEIVES in one sweep
        volume = {"allgather": 4 * nY * (nX - nX // size), "halo": 4 * nY * min(2, size - 1)}
        if rank == 0:
            print(f"\nMap {nX} x {nY}, {size} rank(s)", flush=True)
        for name, func in (("allgather", lambda: solve_allgather(comm, T)),
                           ("halo", lambda: solve_halo(comm, T, student))):
            try:
                seconds, (J, sweeps) = timed(comm, func)
            except NotImplementedError:
                if rank == 0:
                    print(f"  {name}: not done yet", flush=True)
                continue
            if rank == 0:
                ok = "OK" if np.array_equal(J, correct) else "WRONG RESULT"
                if name == "halo" and ok == "OK":
                    answer = (J, T, target, scale)
                print(f"  {name:<10}{seconds:9.4f} s   {volume[name] / 1000:8.1f} kB received per sweep"
                      f"   {sweeps:5d} sweeps   {ok}", flush=True)
    if answer:
        helpers.draw_paths(*answer)


if __name__ == "__main__":
    main()
