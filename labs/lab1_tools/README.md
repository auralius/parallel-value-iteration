# Lab 1: faster is not the same as parallel

**Goal:** write the same computation in four ways, and explain the timings.

## Tasks

1. Read `sweep_python` in `sweeps.py`. Work out one sweep of a 3 x 3 map on paper.
2. Complete `sweep_numpy`.
3. Complete `sweep_numba_serial`.
4. Complete `sweep_numba_parallel`.

Run `python run.py` after each step.

## Questions

1. How much faster is serial Numba than plain Python? How many threads did it use?
   So what caused the improvement?
2. Compare the parallel version with one, two or more threads, for each map size. Where does
   adding threads help most, and where least? Do more threads always help? How many real
   cores does your computer have?
3. Why does the sweep write to `J_new` and not directly to `J`? What could go wrong
   with several threads if it wrote to `J`?
4. NumPy uses one thread here. Is it faster or slower than your serial Numba loops?
   Suggest a reason. Hint: look up *SIMD*.
5. A friend says: "My parallel version is 100 times faster on 4 cores."
   What did your friend probably do wrong?
6. `J` holds only costs, not directions. Read `follow_path` in
   `common/course_helpers.py`. How does it find the way to the target? Why is it enough
   to do this once, after the last sweep?

**Bonus:** write a one-thread `sweep_numba_simd` that is as fast as NumPy.
Hint: remove every `if` from the inner loop. `run.py` finds the function by its name.
