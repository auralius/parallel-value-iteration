"""Shared helpers for all labs. Students do not need to edit this file.

The problem
-----------
Find the cheapest path from EVERY cell of the map to ONE target.

T[x, y] : cost of ENTERING cell (x, y). Free cell = 1, obstacle = 255, target = 0.
J[x, y] : cheapest known cost to travel from (x, y) to the target.

One sweep updates every cell from its 3x3 neighbourhood (including itself):

    J_new[x, y] = min over neighbours n of ( J[n] + T[n] )

Sweeps are repeated until nothing changes. All arrays are int32.
"""
import heapq
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OBSTACLE = 255
BIG = 1_000_000_000  # "infinity" that still leaves room to add 255 in int32

# map name -> target cell at scale 1
TARGETS = {"bugtrap1": (69, 15)}

# J knows the way from every cell. These three are only examples for the drawing.
STARTS = [(43, 53), (93, 53), (48, 104)]


def load_map(name="bugtrap1", scale=1):
    """Return (T, target). scale=3 makes the map 3x larger in each direction."""
    img = Image.open(ROOT / "maps" / f"{name}.png").convert("L")
    if scale > 1:
        img = img.resize((img.width * scale, img.height * scale), Image.NEAREST)
    grey = np.asarray(img).T  # the first index is x, as in the rest of the repo
    T = np.where(grey < 127, OBSTACLE, 1).astype(np.int32)
    target = tuple(scale * c for c in TARGETS[name])
    T[target] = 0
    return T, target


def reference_cost(T, target):
    """Correct answer from Dijkstra's algorithm, used to check your result."""
    nX, nY = T.shape
    cost = T.tolist()
    D = [[BIG] * nY for _ in range(nX)]
    D[target[0]][target[1]] = 0
    queue = [(0, target[0], target[1])]
    while queue:
        d, x, y = heapq.heappop(queue)
        if d > D[x][y]:
            continue
        new = d + cost[x][y]
        for ux in (-1, 0, 1):
            for uy in (-1, 0, 1):
                xn, yn = x + ux, y + uy
                if 0 <= xn < nX and 0 <= yn < nY and new < D[xn][yn]:
                    D[xn][yn] = new
                    heapq.heappush(queue, (new, xn, yn))
    return np.array(D, dtype=np.int32)


def solve(sweep, T, max_sweeps=100_000):
    """Repeat sweep(J, T, J_new) until J stops changing. Return (J, sweeps)."""
    J = np.zeros_like(T)
    J_new = np.empty_like(T)
    for k in range(1, max_sweeps + 1):
        sweep(J, T, J_new)
        if np.array_equal(J, J_new):
            return J_new, k
        J, J_new = J_new, J
    raise RuntimeError("no convergence: check your sweep")


def best_time(func, repeats=3):
    """Run func() several times. Return (shortest time in seconds, last result)."""
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        result = func()
        best = min(best, time.perf_counter() - start)
    return best, result


# Same order as in the rest of the repo. Straight moves come first, so when two moves
# cost the same, the path goes straight and does not zigzag.
MOVES = [(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1), (-1, -1), (1, 1), (-1, 1), (1, -1)]


def best_neighbour(J, T, x, y):
    """Return the neighbour of (x, y) from which the target is cheapest to reach.

    J must be the final, converged result. J tells us how expensive every cell is,
    but not which way to go, so we ask the neighbours again.
    """
    nX, nY = T.shape
    best = 2 * BIG
    for ux, uy in MOVES:
        xn = x + ux
        yn = y + uy
        if xn < 0 or xn > nX - 1 or yn < 0 or yn > nY - 1:
            continue
        cost = int(J[xn, yn]) + int(T[xn, yn])
        if cost < best:
            best = cost
            x_best, y_best = xn, yn
    return x_best, y_best


def follow_path(J, T, start, target):
    """Walk from ANY start cell to the target: always go to the best neighbour."""
    x, y = start
    path = [(x, y)]
    while (x, y) != tuple(target):
        x, y = best_neighbour(J, T, x, y)
        path.append((x, y))
        if len(path) > T.size:
            raise RuntimeError("the path never arrives: J is not correct")
    return np.array(path)


def draw_arrows(J, T, target, filename="arrows.png"):
    """Draw the best move of EVERY cell as an arrow. For small maps.

    The arrows are shapes, not text, so the picture looks the same on every computer.
    Row 0 is at the top, as in 0_fundamental/basic.py.
    """
    import matplotlib
    matplotlib.use("Agg")  # write a file, open no window
    import matplotlib.pyplot as plt

    rows, cols = T.shape
    fig, ax = plt.subplots(figsize=(0.5 * cols, 0.5 * rows))
    for x in range(rows):
        for y in range(cols):
            color = "white"
            if (x, y) == tuple(target):
                color = "tab:red"
                ax.text(y, x, "T", color="white", ha="center", va="center",
                        fontsize=15, fontweight="bold")
            elif T[x, y] == OBSTACLE:
                color = "0.2"
            else:
                xn, yn = best_neighbour(J, T, x, y)
                dx, dy = xn - x, yn - y              # dx: down, dy: to the right
                size = 0.32 if dx == 0 or dy == 0 else 0.25
                ax.annotate("", xytext=(y - size * dy, x - size * dx),
                            xy=(y + size * dy, x + size * dx),
                            arrowprops=dict(arrowstyle="-|>", color="tab:blue", lw=1.8,
                                            mutation_scale=12, shrinkA=0, shrinkB=0))
            ax.add_patch(plt.Rectangle((y - 0.5, x - 0.5), 1, 1, facecolor=color,
                                       edgecolor="0.75", linewidth=0.8, zorder=0))
    ax.set_xlim(-0.52, cols - 0.48)
    ax.set_ylim(rows - 0.48, -0.52)
    ax.set_aspect("equal")
    ax.axis("off")
    file = Path(sys.argv[0]).resolve().parent / filename
    fig.savefig(file, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Picture saved in {file}")


def small_map():
    """A 10 x 10 map with a wall, small enough to draw with arrows."""
    T = np.ones((10, 10), dtype=np.int32)
    T[4, 1:8] = OBSTACLE
    T[4:8, 7] = OBSTACLE
    target = (8, 4)
    T[target] = 0
    return T, target


def draw_paths(J, T, target, scale=1, filename="path.png"):
    """Draw the map and three paths, and save the picture next to run.py."""
    import matplotlib
    matplotlib.use("Agg")  # write a file, open no window
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.imshow(T.T, cmap="gray_r", vmin=0, vmax=OBSTACLE)
    for i, (start, color) in enumerate(zip(STARTS, ("red", "blue", "lime")), 1):
        path = follow_path(J, T, tuple(scale * c for c in start), target)
        ax.plot(path[:, 0], path[:, 1], color=color, linewidth=2)
        ax.text(*path[0], f"  start {i}", color=color)
    ax.text(*target, "  target", color="orange")
    file = Path(sys.argv[0]).resolve().parent / filename
    fig.savefig(file, dpi=120)
    plt.close(fig)
    print(f"  Paths saved in {file}")


def load_student_module(run_file, name):
    """Import <name>.py next to run.py, or the solution if --solutions is given."""
    folder = Path(run_file).resolve().parent
    if "--solutions" in sys.argv:
        folder = ROOT / "solutions" / folder.name
    spec = importlib.util.spec_from_file_location(name, folder / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
