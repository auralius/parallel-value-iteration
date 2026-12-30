"""Check and time the sweeps:  python run.py"""
import sys
from pathlib import Path

import numba
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import course_helpers as helpers

SCALES = [1, 3, 5]
LAST_CORRECT = {}  # map size -> latest correct J, used to draw the paths


def measure(sweep, T, correct, repeats=3):
    helpers.solve(sweep, np.zeros((8, 8), dtype=np.int32))  # warm-up: compile first
    seconds, (J, sweeps) = helpers.best_time(lambda: helpers.solve(sweep, T), repeats)
    ok = np.array_equal(J, correct)
    if ok:
        LAST_CORRECT[T.shape] = J
    return seconds, sweeps, ok


def report(label, seconds, sweeps, ok, base):
    speedup = f"{base / seconds:8.3f}" if base else "       -"
    print(f"  {label:<24}{seconds:10.4f} s {speedup}   {sweeps:5d}   {'OK' if ok else 'WRONG RESULT'}")


def main():
    student = helpers.load_student_module(__file__, "sweeps")
    max_threads = numba.get_num_threads()

    print("Value iteration finds the best path from EVERY cell to ONE target (T).")
    T, target = helpers.small_map()
    J, _ = helpers.solve(student.sweep_python, T)
    helpers.draw_arrows(J, T, target)

    for scale in SCALES:
        T, target = helpers.load_map("bugtrap1", scale)
        correct = helpers.reference_cost(T, target)
        print(f"\nMap {T.shape[0]} x {T.shape[1]}")
        print(f"  {'version':<24}{'time':>12} {'vs serial':>8}  sweeps  check")

        base = None
        try:
            base, sweeps, ok = measure(student.sweep_numba_serial, T, correct)
            report("numba, serial", base, sweeps, ok, base)
        except NotImplementedError:
            print("  numba, serial: not done yet")

        if scale == 1:  # plain Python is too slow for the larger maps
            report("plain Python", *measure(student.sweep_python, T, correct, repeats=1), base)
        try:
            report("numpy", *measure(student.sweep_numpy, T, correct), base)
        except NotImplementedError:
            print("  numpy: not done yet")
        if hasattr(student, "sweep_numba_simd"):  # optional bonus
            report("numba, SIMD bonus", *measure(student.sweep_numba_simd, T, correct), base)
        try:
            threads = 1
            while threads <= max_threads:
                numba.set_num_threads(threads)
                result = measure(student.sweep_numba_parallel, T, correct)
                report(f"numba, {threads} thread(s)", *result, base)
                threads *= 2
        except NotImplementedError:
            print("  numba, parallel: not done yet")
        numba.set_num_threads(max_threads)

        if T.shape in LAST_CORRECT:
            helpers.draw_paths(LAST_CORRECT[T.shape], T, target, scale)


if __name__ == "__main__":
    main()
