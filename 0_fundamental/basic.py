# Auralius Manurung
# Universitas Telkom
# March, 2025

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# Integer representation of "a very large number"
INF = 1000


###############################################################################
# Visualize policy (arrow that indicates the action)
###############################################################################
def print_arrow(u,v):
    if u == 1 and v == 0:
        return '🢂'
    elif u == -1 and v == 0:
        return '🢀'
    elif u == 1 and v == 1:
        return '🢆'
    elif u == 1 and v == -1:
        return '🢅'
    elif u == -1 and v == 1:
        return '🢇'
    elif u == -1 and v == -1:
        return '🢄'
    elif u == 0 and v == -1:
        return '🢁'
    elif u == 0 and v == 1:
        return '🢃'
    else:
        return '■'
    

###############################################################################
# Create a map (w x l) with n obstacles
###############################################################################
def create_map(l, w, n):
    M = np.zeros([l, w], dtype=np.int32)

    # 1. Generate the initial random obstacles
    for k in range(n):
        x = np.random.randint(0, l)
        y = np.random.randint(0, w)
        # Avoid placing an obstacle exactly on the target (bottom-right)
        if x == l-1 and y == w-1:
            continue
        M[x, y] = INF

    # 2. Scan the map and seal diagonal corner-cutting gaps
    # We stop at l-1 and w-1 so we don't index out of bounds checking neighbors
    for x in range(l - 1):
        for y in range(w - 1):
            
            # Case 1: Obstacles at top-left and bottom-right
            if M[x, y] == INF and M[x + 1, y + 1] == INF:
                # Seal the gap by placing an obstacle in one of the open corners
                if (x + 1 != l - 1) or (y != w - 1): # Protect target cell
                    M[x + 1, y] = INF
                else:
                    M[x, y + 1] = INF

            # Case 2: Obstacles at bottom-left and top-right
            if M[x + 1, y] == INF and M[x, y + 1] == INF:
                # Seal the gap
                if (x + 1 != l - 1) or (y + 1 != w - 1): # Protect target cell
                    M[x + 1, y + 1] = INF
                else:
                    M[x, y] = INF

    return M


###############################################################################
# Visualize the map
#  ~ : no obstacle
#  * : obstacle
###############################################################################
def draw_map(M):
    nr, nc = M.shape
    for i in range(nr):
        s = ''
        for j in range(nc):
            if M[i, j] == 0:
                s = s + '~'
            elif M[i, j] == INF:
                s = s + '*'
        print(s)


###############################################################################
# Draw the policy as a picture. The arrows are shapes, not characters, so the
# result does not depend on the font of the terminal.
#  dark square   : obstacle
#  yellow square : trapped, there is no route to the target
#  red square    : target
###############################################################################
def draw_policy(Uxstar, Uystar, obstacle, tgt):
    nr, nc = obstacle.shape
    trapped = (Uxstar == 0) & (Uystar == 0) & ~obstacle
    trapped[tgt[0], tgt[1]] = False

    # Colors of the squares (red, green, blue)
    img = np.ones([nr, nc, 3])
    img[obstacle] = [0.2, 0.2, 0.2]
    img[trapped] = [1.0, 0.85, 0.3]
    img[tgt[0], tgt[1]] = [0.85, 0.15, 0.15]

    fig, ax = plt.subplots(figsize=(0.24 * nc, 0.24 * nr))
    ax.imshow(img)

    # One arrow for every cell that has a best move
    row, col = np.nonzero((Uxstar != 0) | (Uystar != 0))
    right = Uxstar[row, col]
    down = Uystar[row, col]
    length = 0.75 / np.sqrt(right**2 + down**2) # diagonal arrows get the same length
    ax.quiver(col, row, length * right, length * down, color='tab:blue',
              angles='xy', scale_units='xy', scale=1, pivot='mid',
              units='xy', width=0.11, headwidth=4, headlength=4, headaxislength=3.5)

    ax.set_xticks(np.arange(-0.5, nc), [])
    ax.set_yticks(np.arange(-0.5, nr), [])
    ax.grid(color='0.85', linewidth=0.5)
    ax.tick_params(length=0)

    fn = Path(__file__).resolve().parent / 'policy.png'
    fig.savefig(fn, dpi=100, bbox_inches='tight')
    print('\nPicture saved in', fn)
    plt.show()


###############################################################################
# Main function
# Create a map (50 x 50) with 500 obstacles
###############################################################################
print("Generating map and obstacles:")
N = 50 
M = create_map(N, N, 500) # Map: 0 is a free cell, INF is an obstacle
draw_map(M)
print("\n")

# Obstacle flag: True for an obstacle. This never changes.
obstacle = (M == INF)

# Cost matrix of value functions. INF means: no route to the target is known yet.
J = np.full([N, N], INF, dtype=np.int32)

# Policy matrix
Uxstar = np.zeros([N, N])
Uystar = np.zeros([N, N])

# Set target: bottom right corner
tgt = [N-1, N-1]
J[tgt[0], tgt[1]] = -1
print(J)
      
# Define the elements for the states (X and Y) and actions (Ux and Uy)
U = np.array([-1, 0, 1])
X = np.arange(0, N)
Y = np.arange(0, N)

max_iters = 1000
for k  in range(max_iters):
    J_ = J.copy()
    for x in X:
        for y in Y:
            if obstacle[x, y] or J[x, y] < 0: # skip obstacles and the target
                continue

            cost = INF
            for ux in U:
                for uy in U:
                    xn = x + ux
                    yn = y + uy

                    # Make sure we are still inside the map!
                    if xn > N-1 or xn < 0 or yn > N-1 or yn < 0:
                        continue
                    
                    cost_ = 1 + J[xn, yn]
                    if cost_ < cost:
                        cost = cost_
                        Uxstar[x, y] = uy
                        Uystar[x, y] = ux

            J_[x,y] = cost

    if np.allclose(J, J_): # No more changes in the value functions
        print("\nConverged after", k, "iterations!\n")
        break

    J = J_.copy()

# Display the results!
print('Policy matrix:')
for i in range(N):
    c = ''
    for j in range(N):
        if i == tgt[0] and j == tgt[1]:
            c = c + '\t' + 'T'
            continue

        c = c + '\t' + print_arrow(Uxstar[i,j], Uystar[i,j])
    print(c.expandtabs(2))

draw_policy(Uxstar, Uystar, obstacle, tgt)
