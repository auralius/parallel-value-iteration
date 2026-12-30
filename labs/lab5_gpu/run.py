"""Check and time the GPU version:  python run.py
Without a GPU, the same code runs on the CPU with NumPy and SciPy."""
import sys
from pathlib import Path

import numpy as np
import scipy.ndimage
from numba import njit, prange

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import course_helpers as helpers

SCALES = [1, 3, 5]
CHECKS = [1, 10, 50]


@njit(parallel=True)
def sweep_cpu(J, T, J_new):
    """CPU baseline 1: compiled loops on all cores."""
    nX, nY = T.shape
    for x in prange(nX):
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


def find_device():
    try:
        import cupy
        import cupyx.scipy.ndimage
        if cupy.is_available():
            return cupy, cupyx.scipy.ndimage, "GPU, CuPy"
    except ImportError:
        pass
    print("*** No GPU found. Running on the CPU: use this to check correctness only. ***")
    return np, scipy.ndimage, "CPU, SciPy"


def main():
    student = helpers.load_student_module(__file__, "minpool")
    xp, ndimage, device = find_device()
    on_gpu = xp is not np

    def run(T, check_every):
        J, sweeps = student.solve_minpool(T, xp, ndimage, check_every)
        # Copying the answer back also waits until the GPU has really finished.
        return (xp.asnumpy(J) if on_gpu else J), sweeps

    helpers.solve(sweep_cpu, np.ones((8, 8), dtype=np.int32) * 0)  # warm-up: compile first
    try:
        run(np.zeros((8, 8), dtype=np.int32), 1)
    except NotImplementedError:
        print("sweep_minpool / solve_minpool: not done yet")
        return

    answer = None
    for scale in SCALES:
        T, target = helpers.load_map("bugtrap1", scale)
        correct = helpers.reference_cost(T, target)
        loops, (J, sweeps) = helpers.best_time(lambda: helpers.solve(sweep_cpu, T))
        # CPU baseline 2: your own code, with NumPy and SciPy on one core
        pool, _ = helpers.best_time(lambda: student.solve_minpool(T, np, scipy.ndimage, 1))
        base = min(loops, pool)  # the GPU must beat the BEST CPU version
        print(f"\nMap {T.shape[0]} x {T.shape[1]}")
        print(f"  {'CPU, Numba, all cores':<30}{loops:9.4f} s   speedup {base / loops:5.2f}   {sweeps:5d} sweeps")
        print(f"  {'CPU, SciPy, one core':<30}{pool:9.4f} s   speedup {base / pool:5.2f}   {sweeps:5d} sweeps")
        for check_every in CHECKS:
            seconds, (J, sweeps) = helpers.best_time(lambda: run(T, check_every))
            ok = "OK" if np.array_equal(J, correct) else "WRONG RESULT"
            if ok == "OK":
                answer = (J, T, target, scale)
            label = f"{device}, check every {check_every}"
            print(f"  {label:<30}{seconds:9.4f} s   speedup {base / seconds:5.2f}   {sweeps:5d} sweeps   {ok}")
    if answer:
        helpers.draw_paths(*answer)


if __name__ == "__main__":
    main()
