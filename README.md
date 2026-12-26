# Parallel value iteration

The problem here is similar to:

https://www.mathworks.com/matlabcentral/fileexchange/39034-finding-an-optimal-path-on-the-terrain

However, instead of having a terrain map where the costs correspond to the terrain heights, we now have a binary map where the cost value describes the obstacle existence. 

**The problem: find the cheapest path from every position in the map to one target.** Value iteration does this for all positions at once, so it does not need a start position. When it is finished, you can start anywhere and follow the best move of each position to the target. The colored lines in the pictures below are only three examples.

**The main objective here is to parallelize the value iteration algorithm by using different frameworks/methods.**

Implemented frameworks so far:

- Vanilla: no parallelization
- Vectorized: state-and-input flattening to eliminate nested-for, this process only relies on NumPy 
- Cython: nested parallel-for with OpenMP and Cython
- Numba: nested parallel-for with Numba
- Python multiprocessing: multiprocessing is applied to the outer-most loop, the remaining nested-loop is accelerated by using Numba
- MPI: MPI is applied to the outer-most loop, the remaining nested-loop is accelerated by using Numba
- CuPy: the vectorized version, moved to an NVIDIA GPU

### Libraries to install

All versions need these:

```
pip install numpy matplotlib pillow
```

Some versions need more:

| Folder | Also install |
|---|---|
| `0_fundamental` | nothing, `pillow` is not needed |
| `0_vanilla`, `1_vectorized` | nothing |
| `2_cythonized` | `pip install cython setuptools`, and a C compiler |
| `3_numba`, `4_multiprocess` | `pip install numba` |
| `5_mpi4py` | `pip install numba mpi4py`, and an MPI library such as MPICH, Open MPI or Microsoft MPI |
| `6_cupy` | see [6_cupy/README.md](./6_cupy/README.md) |

Run the demos from the root folder of this repository, for example:

```
python ./3_numba/demo1.py
```

In a notebook, restart the session before running a demo from another folder. Every folder has its own `path_planner.py`, and the notebook keeps using the first one that it loaded.

### For the Cython version:

To compile the path_planner.pyx file: 

```
python setup.py build_ext --inplace
```

For Windows, open `setup.py` and simply replace `-fopenmp` with `/openmp`.

### For the MPI version:

Run the demo file by using the `mpiexec` command, for example:

```
mpiexec -n 2 python ./5_mpi4py/demo1.py
```

where ``-n 2`` represents the number of CPU cores.


### For the CuPy version:

This version needs an NVIDIA GPU, or Google Colab with a GPU runtime. See [6_cupy/README.md](./6_cupy/README.md).

### Map files

* Fundamental path-fiding-on-map problem can be found here: https://github.com/auralius/parallel-value-iteration/tree/main/0_fundamental

![](https://github.com/auralius/parallel-value-iteration/blob/main/0_fundamental/result.png)


* The binary occupacy maps are the PNG files located in `maps/` directory. Maps file are taken from https://imr.ciirc.cvut.cz/planning/maps.xml.
 

![](https://github.com/auralius/binary_terrain_value_iteration/blob/paper/result1.png?raw=true)

![](https://github.com/auralius/binary_terrain_value_iteration/blob/paper/result2.png?raw=true)

![](https://github.com/auralius/binary_terrain_value_iteration/blob/paper/result3.png?raw=true)



