"""Lab 1: four versions of the same sweep. Edit this file only.

Every function reads J and T and writes its result into J_new.
Do not change J or T. See common/course_helpers.py for the meaning of J and T.
"""
import numpy as np
from numba import njit, prange


def sweep_python(J, T, J_new):
    """GIVEN: plain Python. Read this first."""
    nX, nY = T.shape
    for x in range(nX):
        for y in range(nY):
            best = 1_000_000_000
            for ux in (-1, 0, 1):
                for uy in (-1, 0, 1):
                    xn = x + ux
                    yn = y + uy
                    # Make sure we are still inside the map!
                    if xn < 0 or xn > nX - 1 or yn < 0 or yn > nY - 1:
                        continue
                    cost = J[xn, yn] + T[xn, yn]
                    if cost < best:
                        best = cost
            J_new[x, y] = best


def sweep_numpy(J, T, J_new):
    """TODO 1: no loop over x or y. A loop over the 9 neighbours is fine.

    Hint: np.pad(J + T, 1, mode="edge") adds a border, so that all 9
    shifted copies can be taken as slices of the same size.
    Combine them with np.minimum. Write the result with J_new[:] = ...
    """
    raise NotImplementedError


def sweep_numba_serial(J, T, J_new):
    """TODO 2: the plain Python loops, compiled with @njit. One thread."""
    raise NotImplementedError


def sweep_numba_parallel(J, T, J_new):
    """TODO 3: like TODO 2, but the rows are shared among threads.

    Hint 1: @njit(parallel=True), and prange for ONE of the loops. Which one?
    Hint 2: compare it on 1 thread with your serial version. If it is much slower,
    move the work for one row into its own @njit function, and call that function
    in the prange loop. Numba then compiles it better.
    """
    raise NotImplementedError
