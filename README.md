# Labs: parallel computing

One problem runs through these labs:

> **Find the cheapest path from every cell of a map to one target.**

Value iteration does this for all cells at once. It does not need a start cell. When it is
finished, you can stand anywhere on the map and just follow the arrows. `T` is the target, and
dark squares are obstacles:

![Best move of every cell on a small map](images/small_map.png)

To get there, each cell asks its neighbours again and again: *how expensive is it from you?*
We stop when nothing changes. (Lab 2 and Lab 3b use other, smaller problems.)

| Lab | Topic | Folder | You edit |
|---|---|---|---|
| 1 | Tools: Python, NumPy, Numba, threads | `lab1_tools` | `sweeps.py` |
| 2 | Race conditions, locks, deadlock | `lab2_race` | `counter.py` |
| 3a | Load balancing, when the work is known | `lab3a_triangle` | `partition.py` |
| 3b | Load balancing, when the work is unknown | `lab3b_mandelbrot` | `schedule.py` |
| 4 | MPI: communication between processes | `lab4_mpi` | `halo.py` |
| 5 | GPU: value iteration as min-pooling | `lab5_gpu` | `minpool.py` |

Do the labs in this order.

## Setup

Keep the `labs` folder next to the `maps` folder of the repository.

```
pip install -r labs/requirements.txt
cd labs/lab1_tools
python run.py
```

`run.py` checks your answers and measures the time. You never need to edit it.
Parts that you have not written yet are shown as "not done yet".

Labs 1 and 3a save a small map with arrows, `arrows.png`. In Labs 1, 4 and 5, a correct result is also drawn as a picture, `path.png`, in the folder
of the lab. In Lab 1 the picture appears even before you start, because the plain Python
version is given. Lab 3b saves `mandelbrot.png`.

`common/course_helpers.py` loads the maps, checks the results and draws the paths. All
labs use it, so always keep the whole `labs` folder together. Your editor may mark `import course_helpers` as an error. You can ignore that.

## What to submit

1. Your edited file.
2. A report of at most two pages: the output of `run.py`, your computer's
   processor and number of cores, and your answers to the questions.

## Marks

| Part | Marks |
|---|---|
| Correct results | 40 |
| Careful measurement (repeats, warm-up, computer described) | 25 |
| Explanation | 35 |

**There are no marks for a high speedup.** A slow result with a good
explanation earns more than a fast result without one.

## Rules for honest timing

- Close other programs, and plug in your laptop.
- Never include compilation in the measured time. `run.py` does a warm-up run.
- Repeat, and compare the runs. If they differ a lot, say so in your report.
- Compare a parallel program with the best serial program, not with slow Python.
