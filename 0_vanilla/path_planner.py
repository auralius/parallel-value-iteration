import numpy as np


def terrain_value_iteration(terrain_mtx, target, max_horizon, append=1):
    terrain_mtx[target[0], target[1]] = 0 # set cost at the target to 0

    nX = terrain_mtx.shape[0]
    nY = terrain_mtx.shape[1]
    
    XMIN = 0
    XMAX = nX - 1
    YMIN = 0
    YMAX = nY - 1

    # Create J matrix
    # row -> x
    # column -> y
    J = np.zeros((nX, nY), dtype=np.int32)

    u = np.array([[0,0], [1,0], [0, 1], [-1,0], [0,-1], [-1,-1], [1, 1], [-1,1], [1,-1]], dtype=np.int32)  
    
    descendentX = np.zeros((nX, nY), dtype=np.int32)
    descendentY = np.zeros((nX, nY), dtype=np.int32)

    print('value iteration is running...\n')
    
    for k in range(max_horizon):
        Jprev = J.copy()

        for x in range(nX):
            for y in range(nY):
                xNext = np.array([x,y]) + u                
                xNext = np.clip(xNext, [XMIN, YMIN], [XMAX, YMAX])
                Jplus =  Jprev[xNext[:,0], xNext[:,1]] + terrain_mtx[xNext[:,0], xNext[:,1]] 

                idx = np.argmin(Jplus)                        
                xMin = xNext[idx, 0]
                yMin = xNext[idx, 1]
                    
                J[x, y] = Jplus[idx]

                # Store the current optimal node
                descendentX[x, y] = xMin
                descendentY[x, y] = yMin
            
        
        error = np.linalg.norm(J - Jprev)
        print('episode: ', k, ', error: ', error)
        
        # Stop only when no cell has changed. An error that merely stays the same
        # is not enough: some costs may still be rising by 1 in every sweep.
        if error == 0:
            print('Converged!')
            break

    return descendentX, descendentY
    

def random_proper_policy(nX, nY, target):
    # A "proper" policy: whatever cell we start from, following the arrows always
    # ends at the target.
    #
    # Rule: every cell takes a random move that brings it CLOSER to the target:
    #
    #     |target - (cell + move)|  <  |target - cell|
    #
    # The distance shrinks in every step, so there can be no loops.
    u = np.array([[1,0], [0, 1], [-1,0], [0,-1], [-1,-1], [1, 1], [-1,1], [1,-1]], dtype=np.int32)

    PI_X = np.zeros((nX, nY), dtype=np.int32)
    PI_Y = np.zeros((nX, nY), dtype=np.int32)

    for x in range(nX):
        for y in range(nY):
            distance = (target[0] - x)**2 + (target[1] - y)**2

            for ux, uy in np.random.permutation(u): # try the moves in a random order
                xn = x + ux
                yn = y + uy
                if xn < 0 or xn > nX-1 or yn < 0 or yn > nY-1:
                    continue
                if (target[0] - xn)**2 + (target[1] - yn)**2 < distance:
                    PI_X[x, y] = ux
                    PI_Y[x, y] = uy
                    break
            # Nothing is closer than the target itself, so the target stays in place

    return PI_X, PI_Y


def terrain_policy_iteration(terrain_mtx, target, max_horizon, append=1):
    terrain_mtx[target[0], target[1]] = 0 # set cost at the target to 0

    nX = terrain_mtx.shape[0]
    nY = terrain_mtx.shape[1]

    XMAX = nX - 1
    YMAX = nY - 1

    # Create J matrix
    # row -> x
    # column -> y
    J = np.zeros((nX, nY), dtype=np.int32)

    u = [[0,0], [1,0], [0, 1], [-1,0], [0,-1], [-1,-1], [1, 1], [-1,1], [1,-1]]

    # Initial policy: random, but every cell must eventually reach the target
    PI_X, PI_Y = random_proper_policy(nX, nY, target)

    print('policy iteration is running...\n')

    for j in range(max_horizon):
        # 1. Policy evaluation: how expensive is the CURRENT policy, for every cell?
        # Every cell arrives, in less than nX*nY steps, so this always finishes.
        for k in range(nX*nY + 1):
            Jprev = J.copy()

            for x in range(nX):
                for y in range(nY):
                    xNext = x + PI_X[x, y]
                    yNext = y + PI_Y[x, y]
                    J[x, y] = Jprev[xNext, yNext] + terrain_mtx[xNext, yNext]

            if np.array_equal(J, Jprev): # no change at all
                break

        # 2. Policy improvement: is there a better move than the current one?
        changes = 0
        for x in range(nX):
            for y in range(nY):
                Jplus = J[x, y] # cost of the current move

                for ux, uy in u:
                    xNext = x + ux
                    yNext = y + uy

                    # Make sure we are still inside the map!
                    if xNext < 0 or xNext > XMAX or yNext < 0 or yNext > YMAX:
                        continue

                    Jplus_ = J[xNext, yNext] + terrain_mtx[xNext, yNext]

                    # Change the policy only if the new move is really better
                    if Jplus_ < Jplus:
                        Jplus = Jplus_
                        PI_X[x, y] = ux
                        PI_Y[x, y] = uy
                        changes += 1

        if append == 1:
            print('policy #', j, ', evaluation sweeps: ', k + 1, ', improvements: ', changes)

        if changes == 0:
            print('policy is stable...')
            break

    descendentX = np.arange(nX).reshape(-1, 1) + PI_X
    descendentY = np.arange(nY).reshape(1, -1) + PI_Y

    return descendentX.astype(np.int32), descendentY.astype(np.int32)
