"""Lab 5: value iteration as min-pooling, on the GPU. Edit this file only.

One sweep adds T to J, then takes the smallest value in every 3x3 window.
A CNN pooling layer does the same kind of operation (usually with max).

"xp" is the array library: numpy on the CPU, cupy on the GPU.
"ndimage" is the matching image library. Both pairs share the same functions,
so one piece of code can run on both.
"""


def sweep_minpool(J, T, ndimage):
    """TODO 1: return J_new in one line, using ndimage.minimum_filter.

    Hint: size=3, and mode="nearest" for the border of the map.
    """
    raise NotImplementedError


def solve_minpool(T_cpu, xp, ndimage, check_every=1):
    """TODO 2: solve the map. Return (J, sweeps), with J as an xp array.

    1. Copy T to the device once:          T = xp.asarray(T_cpu)
    2. Start from zeros:                   J = xp.zeros_like(T)
    3. Repeat sweep_minpool. Only on every check_every-th sweep, test whether
       J_new equals J everywhere, and stop if it does.

    On the GPU the test bool((J_new == J).all()) makes the CPU wait for the
    GPU. That is why we do not want to do it after every sweep.
    """
    raise NotImplementedError
