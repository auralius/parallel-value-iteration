import cupy as cp


def terrain_value_iteration(terrain_mtx, target, max_horizon, append=1, check_every=10):
    '''
    GPU version of 1_vectorized. Compare the two files side by side.

    Differences from a plain np -> cp replacement:
    - The neighbour indices never change, so they are computed once, before the loop.
    - The path (argmin) is only needed at the end, so it is computed once, after the loop.
    - Convergence is only tested on every check_every-th iteration, because the test
      forces the CPU to wait for the GPU.

    The inputs and outputs are NumPy arrays on the CPU.
    '''
    terrain_mtx[target[0], target[1]] = 0 # set cost at the target to 0

    nX = terrain_mtx.shape[0]
    nY = terrain_mtx.shape[1]
    nXY = nX*nY

    # Copy the map from CPU to GPU, only once
    terrain = cp.asarray(terrain_mtx, dtype=cp.int32)

    # Create J matrix
    # row -> x
    # column -> y
    J = cp.zeros((nX, nY), dtype=cp.int32)

    u = cp.array([[0,0], [1,0], [0, 1], [-1,0], [0,-1], [-1,-1], [1, 1], [-1,1], [1,-1]], dtype=cp.int32)

    # All states, flattened: one row per state
    x = cp.repeat(cp.arange(0, nX, dtype=cp.int32), nY).reshape(-1, 1)
    y = cp.tile(cp.arange(0, nY, dtype=cp.int32), nX).reshape(-1, 1)

    # All next states: one row per state, one column per input
    xNext = cp.clip(x + u[:, 0], 0, nX - 1)
    yNext = cp.clip(y + u[:, 1], 0, nY - 1)

    print('value iteration is running...\n')

    for k in range(max_horizon):
        Jprev = J
        Jplus = Jprev[xNext, yNext] + terrain[xNext, yNext]
        J = Jplus.min(axis=1).reshape(nX, nY)

        if (k + 1) % check_every == 0:
            # int() copies one number to the CPU, so the CPU must wait here
            changed = int(cp.count_nonzero(J != Jprev))

            if append == 1:
                print('episode: ', k, 'changed cells: ', changed)

            if changed == 0:
                print('Converged!')
                break

    # Find the optimal next node of every state
    n = cp.arange(0, nXY)
    idx = cp.argmin(J[xNext, yNext] + terrain[xNext, yNext], axis=1)
    descendentX = xNext[n, idx].reshape(nX, nY)
    descendentY = yNext[n, idx].reshape(nX, nY)

    # Copy the results from GPU to CPU. This also waits until the GPU has finished,
    # so a timer that is stopped after this function is correct.
    return cp.asnumpy(descendentX), cp.asnumpy(descendentY)
