# Lab 3a: share the work fairly

**Goal:** give every thread the same amount of *work*, not the same number of *rows*.

This is still path planning: find the shortest path from **every** free cell to **one**
target. Only the map is special. It is a triangle, here with 8 rows:

![Triangle map with 8 rows and the best move of every free cell](../images/triangle.png)

Row 0 has 1 free cell, and the last row has 8. In the lab the map has 400 rows, so the last
row has 400 free cells. Obstacles are skipped, so the last rows take much longer than the
first.

## Tasks

Complete these functions in `partition.py`, in this order:

1. `row_work`: the work in each row.
2. `imbalance`: busiest thread divided by average thread.
3. `equal_work`: bounds that balance the work.

Run `python run.py`. It saves `partition.png`, where every coloured band is one thread, and
the lines are paths to the target. Part A only counts work, so it gives the same numbers on
every computer. Part B measures time.

## Questions

1. With 2 threads and equal rows, which thread waits, and for how long?
2. The best possible speedup is *threads / imbalance*. Calculate it for equal rows
   with 2, 4 and 8 threads. Compare your computer's measured speedup with it.
3. Your prediction and measurement will not match exactly. Give two reasons.
4. Part B also lets Numba hand out the rows in chunks. What is good and what is bad
   about very small chunks? And about very large ones?
5. `equal_work` needs to know the work in advance. Give an example of a problem
   where that is impossible. What would you do then?
