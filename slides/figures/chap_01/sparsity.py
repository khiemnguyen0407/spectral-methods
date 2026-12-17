"""fig_sparsity.py - sparsity patterns of the 2nd-order, 4th-order and spectral
differentiation matrices for N = 16  (slide "Towards spectral methods")"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import circulant

# First columns of the three circulant matrices
N = 16; h = 2*np.pi/N; j = np.arange(1, N)
c2 = np.zeros(N); c2[[1, -1]] = [-1/2, 1/2]
c4 = np.zeros(N); c4[[1, 2, -2, -1]] = [-2/3, 1/12, -1/12, 2/3]
cs = np.concatenate([[0], 0.5*(-1.0)**j/np.tan(j*h/2)])

fig, axs = plt.subplots(1, 3, figsize=(9, 3.1))
for ax, c, t in zip(axs, [c2, c4, cs], ['2nd order', '4th order', 'spectral']):
    ax.spy(circulant(c), markersize=5, color='#3a32a6')
    ax.set_title(t, fontsize=14); ax.set_xticks([]); ax.set_yticks([])
plt.tight_layout()
plt.show()
