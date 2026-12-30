"""Check and time the counters:  python run.py"""
import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import course_helpers as helpers

PROCESSES = 4
N = 50_000          # additions per process
TRANSFERS = 100
TIMEOUT = 20        # seconds. After this, we assume a deadlock.
NOT_DONE = 3        # exit code of a process that found an unfinished TODO


def child(name, args, barrier, clock, i):
    """Runs in every process: load the student's file and call one function."""
    student = helpers.load_student_module(__file__, "counter")
    barrier.wait()                       # everybody starts together
    clock[2 * i] = time.time()
    try:
        getattr(student, name)(*args)
    except NotImplementedError:
        sys.exit(NOT_DONE)
    clock[2 * i + 1] = time.time()


def run_together(name, args_per_process, timeout=TIMEOUT):
    """Return (status, seconds). Status: ok, not done, deadlock or error."""
    count = len(args_per_process)
    barrier = mp.Barrier(count)
    clock = mp.Array("d", 2 * count, lock=False)
    processes = [mp.Process(target=child, args=(name, args, barrier, clock, i))
                 for i, args in enumerate(args_per_process)]
    for p in processes:
        p.start()
    deadline = time.time() + timeout
    for p in processes:
        p.join(max(0, deadline - time.time()))
    stuck = [p for p in processes if p.is_alive()]
    for p in stuck:
        p.terminate()
        p.join()
    if stuck:
        return "deadlock", None
    codes = [p.exitcode for p in processes]
    if NOT_DONE in codes:
        return "not done", None
    if any(codes):
        return "error", None
    return "ok", max(clock[1::2]) - min(clock[0::2])


def count(name, processes, n):
    counter = mp.Value("i", 0, lock=False)
    lock = mp.Lock()
    status, seconds = run_together(name, [(counter, lock, n)] * processes)
    return status, seconds, counter.value


def main():
    total = PROCESSES * N
    print(f"Part A: {PROCESSES} processes add 1 to the same counter, {N} times each")
    print(f"  The correct answer is {total}\n")
    print("  add_unsafe, five times:")
    for _ in range(5):
        _, _, value = count("add_unsafe", PROCESSES, N)
        print(f"    {value:>8}   lost: {total - value}")

    print(f"\nPart B: correct and fast?")
    _, base, value = count("add_unsafe", 1, total)
    print(f"  {'one process, no lock':<24}{value:>8}   {base:8.4f} s")
    for name in ("add_safe", "add_fast"):
        status, seconds, value = count(name, PROCESSES, N)
        if status != "ok":
            print(f"  {name:<24}{status}")
            continue
        check = "OK" if value == total else "WRONG RESULT"
        print(f"  {name:<24}{value:>8}   {seconds:8.4f} s   speedup {base / seconds:6.2f}   {check}")

    print(f"\nPart C: two processes move coins in opposite directions")
    for name, timeout in (("transfer_deadlock", 5), ("transfer_safe", TIMEOUT)):
        accounts = mp.Array("i", [1000, 1000], lock=False)
        locks = (mp.Lock(), mp.Lock())
        status, seconds = run_together(name, [(accounts, locks, 0, 1, TRANSFERS),
                                              (accounts, locks, 1, 0, TRANSFERS)], timeout)
        if status == "deadlock":
            print(f"  {name:<24}DEADLOCK: still waiting after {timeout} s, so we stopped it")
        elif status != "ok":
            print(f"  {name:<24}{status}")
        else:
            check = "OK" if list(accounts) == [1000, 1000] else "WRONG RESULT"
            print(f"  {name:<24}accounts {list(accounts)}   {seconds:.2f} s   {check}")


if __name__ == "__main__":
    main()
