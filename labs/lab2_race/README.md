# Lab 2: the counter that cannot count

**Goal:** see a race condition, fix it with a lock, then make the fix fast.

`counter.value += 1` looks like one step, but it is three: read, add, write.
Two processes can mix their steps:

| Process 1 | Process 2 | Counter in memory |
|---|---|---|
| reads 5 | | 5 |
| | reads 5 | 5 |
| writes 6 | | 6 |
| | writes 6 | **6, but it should be 7** |

## Tasks

1. Run `python run.py` before you change anything. Look at Part A.
2. Complete `add_safe` in `counter.py`.
3. Complete `add_fast`.
4. Look at `transfer_deadlock`, then complete `transfer_safe`.

Use a terminal. Do not copy this lab into notebook cells: `multiprocessing` often fails
there on Windows and macOS.

## Questions

1. Run Part A several times. Is the result always wrong? Is it always the same? Why does
   that make this kind of error hard to find?
2. Can the wrong result be larger than the correct one? Why, or why not?
3. Is `add_safe` faster or slower than one process without a lock? Explain.
4. Why is `add_fast` correct, although it adds without a lock most of the time?
5. Draw a table like the one above that shows how `transfer_deadlock` gets stuck.
6. In value iteration we read `J` and write `J_new`, without any lock. Why is there no race?
