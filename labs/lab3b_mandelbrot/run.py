"""Check and time the schedules:  python run.py"""
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
from numba import njit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import course_helpers as helpers

ROWS, COLS = 1200, 1200
MAX_ITER = 500
WORKERS = max(2, os.cpu_count() or 2)
REPEATS = 5
CHUNKS = [1, 10, 100, 600]


@njit(nogil=True)       # nogil: several Python threads can run this at the same time
def compute_rows(start, end, image):
    """Compute rows start..end-1. Return the total number of iterations, the "work"."""
    rows, cols = image.shape
    work = 0
    for r in range(start, end):
        ci = -1.3 + 1.6 * r / rows
        for c in range(cols):
            cr = -2.1 + 2.8 * c / cols
            zr = zi = 0.0
            k = 0
            while k < MAX_ITER and zr * zr + zi * zi <= 4.0:
                zr, zi = zr * zr - zi * zi + cr, 2 * zr * zi + ci
                k += 1
            image[r, c] = k
            work += k
    return work


class Shared:
    """Shared by all workers in the dynamic schedule."""
    def __init__(self):
        self.next_row = 0
        self.lock = threading.Lock()


class Run:
    """Starts the workers, and records what each of them does."""
    def __init__(self, workers):
        self.workers = workers
        self.image = np.zeros((ROWS, COLS), dtype=np.int32)
        self.work = [0] * workers
        self.visits = [[] for _ in range(workers)]
        self.errors = []

    def start(self, function, make_args):
        def body(w):
            def compute(a, b):
                if not 0 <= a <= b <= ROWS:
                    raise ValueError(f"compute({a}, {b}) is outside the image")
                self.visits[w].append((a, b))
                self.work[w] += compute_rows(a, b, self.image)
            try:
                function(*make_args(w), compute)
            except Exception as error:
                self.errors.append(error)

        threads = [threading.Thread(target=body, args=(w,)) for w in range(self.workers)]
        begin = time.perf_counter()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.seconds = time.perf_counter() - begin
        if self.errors:
            raise self.errors[0]
        return self

    def check(self, correct):
        times = np.zeros(ROWS, dtype=int)
        for visits in self.visits:
            for a, b in visits:
                times[a:b] += 1
        if (times == 0).any():
            return f"WRONG: {(times == 0).sum()} rows were never computed"
        if (times > 1).any():
            return f"WRONG: {(times > 1).sum()} rows were computed more than once"
        return "OK" if np.array_equal(self.image, correct) else "WRONG RESULT"

    def imbalance(self):
        return max(self.work) / (sum(self.work) / self.workers)


def main():
    student = helpers.load_student_module(__file__, "schedule")
    correct = np.zeros((ROWS, COLS), dtype=np.int32)
    compute_rows(0, 1, correct)          # warm-up: compile first
    base, _ = helpers.best_time(lambda: compute_rows(0, ROWS, correct), REPEATS)

    print("Part A: predicted balance (needs no fast computer)")
    print("  1.00 is perfect. It is the work of the busiest worker / average work.")
    print(f"  {'workers':>7} {'block':>8} {'cyclic':>8}")
    for workers in (2, 4, 8):
        line = f"  {workers:>7}"
        for function in (student.block_worker, student.cyclic_worker):
            try:
                run = Run(workers).start(function, lambda w: (w, workers, ROWS))
                line += f" {run.imbalance():>8.2f}"
            except NotImplementedError:
                line += "  not done yet"
        print(line)

    print(f"\nPart B: measured time with {WORKERS} workers")
    print(f"  {'one worker':<26}{base:8.4f} s   speedup  1.00")

    def show(label, function, make_args):
        try:
            runs = [Run(WORKERS).start(function, make_args()) for _ in range(REPEATS)]
        except NotImplementedError:
            print(f"  {label:<26}not done yet")
            return False
        best = min(runs, key=lambda run: run.seconds)
        checks = [run.check(correct) for run in runs]
        check = next((c for c in checks if c != "OK"), "OK")
        print(f"  {label:<26}{best.seconds:8.4f} s   speedup {base / best.seconds:5.2f}"
              f"   imbalance {best.imbalance():4.2f}   {check}")
        return True

    def dynamic_args(chunk):
        shared = Shared()                # a new counter for every run
        return lambda w: (shared, ROWS, chunk)

    show("block", student.block_worker, lambda: lambda w: (w, WORKERS, ROWS))
    show("cyclic", student.cyclic_worker, lambda: lambda w: (w, WORKERS, ROWS))
    for chunk in CHUNKS:
        if not show(f"dynamic, {chunk} row(s)", student.dynamic_worker,
                    lambda: dynamic_args(chunk)):
            break

    import matplotlib
    matplotlib.use("Agg")                # write a file, open no window
    import matplotlib.pyplot as plt
    file = Path(__file__).resolve().parent / "mandelbrot.png"
    plt.imsave(file, np.log(correct), cmap="magma")
    print(f"\n  Picture saved in {file}")


if __name__ == "__main__":
    main()
