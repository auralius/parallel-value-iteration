# Lab 3b: work that you cannot predict

**Goal:** share work among threads when nobody knows in advance how long each part takes.

Every pixel of the Mandelbrot picture repeats a small calculation until a number becomes
too large, or 500 times. Some pixels need 1 step, others need 500. You only find out by
computing them, so the method of Lab 3a (*know the work, then divide it*) does not
help here.

## Tasks

1. Run `python run.py` and look at `mandelbrot.png`. The brightest pixels need the
   most steps. Which rows are expensive?
2. Complete `cyclic_worker` in `schedule.py`.
3. Complete `dynamic_worker`. You need the lock from Lab 2.

Part A counts work, so its numbers are the same on every computer. Part B measures time.

## Questions

1. Which worker is the busiest in the *block* schedule? Explain with the picture.
2. Why is *cyclic* so well balanced here? Describe a picture for which it would fail.
3. Remove the lock from `dynamic_worker` and run it several times. It will probably still
   say OK. Is it correct? Now add `time.sleep(0.0001)` between reading `next_row` and
   increasing it, and run again. What does this teach you about testing parallel programs?
   Put the lock back before you submit.
4. Compare the chunk sizes. What is the problem with very large chunks? When would chunks
   of 1 row be too small?
5. Why must `compute` be called *outside* the lock?
6. With 2 workers and a picture that is symmetric from top to bottom, how good is *block*?
   Does that make it a good schedule in general?
