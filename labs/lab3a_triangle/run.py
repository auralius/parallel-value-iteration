"""Check and time the partitions:  python run.py"""
import sys
from pathlib import Path

import numba
import numpy as np
from numba import njit, prange

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import course_helpers as helpers

N = 400        # map size
REPEATS = 10   # keep the best of 10 runs, because short timings are noisy
MAX_SWEEPS = 10_000
BIG = helpers.BIG


def triangle_map(n):
    """Row x has x + 1 free cells, so later rows are much more expensive.

    The target is in the middle of the last row. We look for the shortest path from
    every free cell to this target.
    """
    free = np.tril(np.ones((n, n), dtype=np.bool_))
    return free, (n - 1, n // 2)


@njit
def update_row(x, J, free, J_new):
    nX, nY = free.shape
    for y in range(nY):
        if not free[x, y]:
            J_new[x, y] = BIG       # obstacle: skipped, almost no work
            continue
        best = J[x, y]
        for ux in (-1, 0, 1):
            for uy in (-1, 0, 1):
                xn = x + ux
                yn = y + uy
                if xn < 0 or xn > nX - 1 or yn < 0 or yn > nY - 1:
                    continue
                if J[xn, yn] + 1 < best:
                    best = J[xn, yn] + 1
        J_new[x, y] = best


@njit(parallel=True)
def sweep_parts(J, free, J_new, bounds):
    """One loop step per thread. Each thread gets the rows chosen by bounds."""
    for p in prange(len(bounds) - 1):
        for x in range(bounds[p], bounds[p + 1]):
            update_row(x, J, free, J_new)


@njit(parallel=True)
def sweep_chunks(J, free, J_new):
    """Numba hands out the rows, in chunks of the size that we set."""
    for x in prange(free.shape[0]):
        update_row(x, J, free, J_new)


def run_sweeps(sweep, free, target, *extra):
    """Sweep until nothing changes. BIG means: no route to the target is known yet."""
    J = np.full(free.shape, BIG, dtype=np.int32)
    J[target] = 0
    J_new = np.empty_like(J)
    for k in range(1, MAX_SWEEPS + 1):
        sweep(J, free, J_new, *extra)
        if np.array_equal(J, J_new):
            return J, k
        J, J_new = J_new, J
    raise RuntimeError("no convergence")


def draw_partitions(J, free, target, partitions):
    """One picture per partition: a colour band per thread, and three example paths."""
    import matplotlib
    matplotlib.use("Agg")       # write a file, open no window
    import matplotlib.pyplot as plt

    T = np.where(free, 1, helpers.OBSTACLE)
    T[target] = 0
    fig, axes = plt.subplots(1, len(partitions), figsize=(5 * len(partitions), 5))
    for ax, (title, bounds) in zip(axes, partitions):
        image = np.full(free.shape + (3,), 0.85)            # grey: obstacles
        for p in range(len(bounds) - 1):
            rows = slice(bounds[p], bounds[p + 1])
            image[rows][free[rows]] = (0.69, 0.66, 0.93) if p % 2 == 0 else (0.62, 0.88, 0.80)
            ax.text(N * 1.02, (bounds[p] + bounds[p + 1]) / 2, f"thread {p}", va="center")
        ax.imshow(image)
        for start in ((0, 0), (N // 2, N // 2), (4 * N // 5, 3 * N // 4)):
            path = helpers.follow_path(J, T, start, target)
            ax.plot(path[:, 1], path[:, 0], color="black", linewidth=1.5)
        ax.plot(target[1], target[0], "o", color="red", clip_on=False)
        ax.set_title(title)
        ax.set_ylabel("row")
    fig.tight_layout()
    file = Path(__file__).resolve().parent / "partition.png"
    fig.savefig(file, dpi=120)
    plt.close(fig)
    print(f"\n  Picture saved in {file}")


def valid(bounds, rows, parts):
    b = np.asarray(bounds)
    return len(b) == parts + 1 and b[0] == 0 and b[-1] == rows and (np.diff(b) >= 0).all()


def main():
    student = helpers.load_student_module(__file__, "partition")
    threads = numba.get_num_threads()

    print("The shortest path from EVERY free cell to ONE target (T), on a small map:")
    free, target = triangle_map(8)
    J, _ = run_sweeps(sweep_parts, free, target, np.array([0, 8]))
    helpers.draw_arrows(J, np.where(free, 1, helpers.OBSTACLE), target)
    print()

    free, target = triangle_map(N)

    try:
        work = np.asarray(student.row_work(free))
    except NotImplementedError:
        print("row_work: not done yet. Start there.")
        return
    if not np.array_equal(work, np.arange(1, N + 1)):
        print("row_work: WRONG RESULT")
        return

    print("Part A: predicted balance (needs no fast computer)")
    print(f"  {'threads':>7} {'equal rows':>11} {'equal work':>11}")
    try:
        for parts in (2, 4, 8):
            values = []
            for method in (student.equal_rows, student.equal_work):
                bounds = method(work, parts)
                if not valid(bounds, N, parts):
                    print(f"  {method.__name__}: invalid bounds {bounds}")
                    return
                values.append(student.imbalance(work, bounds))
            print(f"  {parts:>7} {values[0]:>11.3f} {values[1]:>11.3f}")
            if parts == 4 and (abs(values[0] - 1.75) > 0.01 or values[1] > 1.02):
                print("  ^ expected about 1.75 for equal rows and below 1.02 for equal work")
    except NotImplementedError:
        print("  imbalance / equal_work: not done yet")
        return

    print(f"\nPart B: measured time with {threads} threads, map {N} x {N}")
    one = np.array([0, N])
    run_sweeps(sweep_parts, free, target, one)      # warm-up: compile first
    base, (correct, sweeps) = helpers.best_time(lambda: run_sweeps(sweep_parts, free, target, one), REPEATS)
    print(f"  {'all rows in one part':<24}{base:9.4f} s   speedup 1.00")

    print(f"  finished after {sweeps} sweeps")

    def show(label, sweep, *extra):
        run_sweeps(sweep, free, target, *extra)
        seconds, (J, _) = helpers.best_time(lambda: run_sweeps(sweep, free, target, *extra), REPEATS)
        ok = "" if np.array_equal(J, correct) else "   WRONG RESULT"
        print(f"  {label:<24}{seconds:9.4f} s   speedup {base / seconds:4.2f}{ok}")

    show("equal rows", sweep_parts, student.equal_rows(work, threads))
    show("equal work", sweep_parts, student.equal_work(work, threads))
    for size in (1, 10, 50, 200):
        with numba.parallel_chunksize(size):
            show(f"chunks of {size} rows", sweep_chunks)

    draw_partitions(correct, free, target,
                    [("equal rows", student.equal_rows(work, 4)),
                     ("equal work", student.equal_work(work, 4))])


if __name__ == "__main__":
    main()
