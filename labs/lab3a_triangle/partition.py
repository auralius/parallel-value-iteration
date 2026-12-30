"""Lab 3a: decide which thread gets which rows. Edit this file only.

"bounds" describes a partition. With bounds = [0, 10, 25, 40]:
    thread 0 gets rows 0..9, thread 1 gets rows 10..24, thread 2 gets rows 25..39
"""
import numpy as np


def equal_rows(work, parts):
    """GIVEN: every thread gets the same NUMBER of rows."""
    return np.array([len(work) * p // parts for p in range(parts + 1)])


def row_work(free):
    """TODO 1: free[x, y] is True for a free cell. Obstacles are skipped,
    so the work in a row is its number of free cells. Return one value per row.
    """
    raise NotImplementedError


def imbalance(work, bounds):
    """TODO 2: return (work of the busiest thread) / (average work per thread).

    1.0 is a perfect balance.
    """
    raise NotImplementedError


def equal_work(work, parts):
    """TODO 3: return bounds so that every thread gets about the same WORK.

    Rows must stay in order, bounds[0] is 0 and bounds[-1] is len(work).
    Hint: look at np.cumsum(work). Where does it pass 1/parts of the total?
    """
    raise NotImplementedError
