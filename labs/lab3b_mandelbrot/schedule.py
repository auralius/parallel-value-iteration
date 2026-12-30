"""Lab 3b: who computes which rows? Edit this file only.

Every worker is a thread that runs one of these functions.

    worker         my number: 0, 1, 2, ...
    workers        how many workers there are
    rows           number of rows in the image
    compute(a, b)  computes the rows a, a+1, ..., b-1

Every row must be computed exactly once.
"""


def block_worker(worker, workers, rows, compute):
    """GIVEN: one large block of rows for every worker."""
    start = rows * worker // workers
    end = rows * (worker + 1) // workers
    compute(start, end)


def cyclic_worker(worker, workers, rows, compute):
    """TODO 1: deal out the rows like playing cards.

    With 3 workers, worker 0 gets rows 0, 3, 6, ... and worker 1 gets 1, 4, 7, ...
    """
    raise NotImplementedError


def dynamic_worker(shared, rows, chunk, compute):
    """TODO 2: take the next rows whenever you are free, until no rows are left.

    shared.next_row   the first row that nobody has taken yet (starts at 0)
    shared.lock       protects shared.next_row, as in Lab 2

    Repeat:
      1. inside the lock: remember next_row, then increase it by chunk
      2. outside the lock: stop if there is nothing left, otherwise compute

    Be careful: the last chunk may be smaller than the others.
    """
    raise NotImplementedError
