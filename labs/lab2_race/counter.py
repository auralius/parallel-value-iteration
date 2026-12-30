"""Lab 2: race conditions, locks and deadlock. Edit this file only.

Several processes run these functions AT THE SAME TIME, with the same counter.

    counter.value    a number in shared memory
    lock             only one process at a time can be inside "with lock:"
"""
import time


def add_unsafe(counter, lock, n):
    """GIVEN, and wrong: the lock is not used."""
    for _ in range(n):
        counter.value += 1


def add_safe(counter, lock, n):
    """TODO 1: like add_unsafe, but protect every single += with the lock."""
    raise NotImplementedError


def add_fast(counter, lock, n):
    """TODO 2: also correct, but use the lock only ONCE per process.

    Hint: count in an ordinary local variable first.
    """
    raise NotImplementedError


def transfer_deadlock(accounts, locks, source, dest, times):
    """GIVEN, and wrong: move 1 coin from source to dest, many times.

    One process runs this with source=0, dest=1.
    The other process runs it with source=1, dest=0.
    """
    for _ in range(times):
        with locks[source]:
            time.sleep(0.001)       # some work, so that the problem shows quickly
            with locks[dest]:
                accounts[source] -= 1
                accounts[dest] += 1


def transfer_safe(accounts, locks, source, dest, times):
    """TODO 3: the same transfers, without a deadlock. Still use both locks.

    Hint: what if every process takes the two locks in the same order?
    """
    raise NotImplementedError
