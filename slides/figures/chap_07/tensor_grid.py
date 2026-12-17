"""tensor_grid.py - Chebyshev tensor-product grid for N = 4 with the 9 interior
nodes numbered lexicographically  (slide "Illustration: N = 4")"""
import numpy as np
import matplotlib.pyplot as plt

red, blue = '#c62a3d', '#3a32a6'
N = 4
x = np.cos(np.pi*np.arange(N + 1)/N)          # x_0 = 1, ..., x_4 = -1
fig, ax = plt.subplots(figsize=(4.4, 4.2))
for t in x:
    ax.plot([t, t], [-1, 1], color=blue, lw=1)
    ax.plot([-1, 1], [t, t], color=blue, lw=1)
X, Y = np.meshgrid(x, x)
bnd = (np.abs(X) == 1) | (np.abs(Y) == 1)
ax.plot(X[bnd], Y[bnd], 'o', mfc='w', mec='k', ms=6)        # boundary: u = 0
k = 1
for j in (3, 2, 1):                           # rows from bottom (y_3) to top (y_1)
    for i in (3, 2, 1):                       # columns from left (x_3) to right (x_1)
        ax.plot(x[i], x[j], 'o', color=red, ms=7)
        ax.text(x[i] + 0.05, x[j] + 0.06, str(k), color=red, fontsize=14)
        k += 1
ax.set_xticks(x[::-1], ['$x_4$', '$x_3$', '$x_2$', '$x_1$', '$x_0$'], fontsize=13)
ax.set_yticks(x[::-1], ['$y_4$', '$y_3$', '$y_2$', '$y_1$', '$y_0$'], fontsize=13)
ax.set_aspect('equal'); ax.set_xlim(-1.1, 1.1); ax.set_ylim(-1.1, 1.1)
for s in ax.spines.values():
    s.set_visible(False)
ax.tick_params(length=0)
plt.tight_layout()
plt.show()
