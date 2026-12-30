# Lab 4: send less

**Goal:** split the map among processes that share no memory, and send only what
the others really need. This is a project for pairs.

In the given version, every process sends all its rows to every other process after
every sweep. But a cell only looks one row up and one row down.

```
rank 0   own rows
         last own row   --->  halo row of rank 1
         halo row       <---  first own row of rank 1
rank 1   own rows
```

## Tasks

1. Read `solve_allgather` in `run.py`.
2. Complete `exchange_halo` in `halo.py`.
3. Complete `everyone_is_done` in `halo.py`.

```
mpiexec -n 1 python run.py
mpiexec -n 2 python run.py
mpiexec -n 4 python run.py
```

**If `-n 4` does not start**, and you see "not enough slots" or `alloc-error`, your
computer has fewer than 4 cores, and Open MPI refuses to start more processes than cores.
Allow it with:

```
mpiexec --oversubscribe -n 4 python run.py
```

The processes then share the cores, so 4 processes can be slower than 2.

If the program hangs, stop it with Ctrl+C. One process is probably waiting for a
message that nobody sent.

## Questions

1. For a map of N x N and P processes, how many values does one process receive per
   sweep in each version? Compare your formulas with the output of `run.py`.
2. What happens to the two amounts when P grows?
3. The halo version sends far less, but it may not be much faster on your computer.
   Why? When would the difference be large?
4. Suppose every process first calls `Send` to a neighbour, and only then `Recv`.
   Why can this hang? How does `Sendrecv` avoid it?
5. Why must all processes agree before they stop?
