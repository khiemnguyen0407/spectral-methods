"""cardinal.py - the cardinal polynomial p_j (p_j(x_i) = delta_ij) on the
Chebyshev grid and its derivative; the dots on p_j' are column j of D_N from
cheb, N = 8, j = 2  (slide "The columns of D_N")"""
import sys
import numpy as np
import matplotlib.pyplot as plt
sys.path.insert(0, '../code/python')       # run from slides/
from cheb_np import cheb

N, j = 8, 2
D, x = cheb(N)
delta = np.zeros(N + 1); delta[j] = 1.0
c = np.polyfit(x, delta, N)                    # p_j: degree-N interpolant
xx = np.linspace(-1, 1, 400)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.2), layout='constrained')
ax1.plot(xx, np.polyval(c, xx), color='#3a32a6', lw=2)
ax1.plot(x, delta, 'ko', ms=6)
ax1.set_title(r'$p_j(x)$:  $p_j(x_i) = \delta_{ij}$', fontsize=14)
ax2.plot(xx, np.polyval(np.polyder(c), xx), color='#3a32a6', lw=2)
ax2.plot(x, D[:, j], 'o', color='#c62a3d', ms=7, label=r'$(D_N)_{ij}$, $i = 0,\dots,N$')
ax2.set_title(r"$p_j'(x)$ and column $j$ of $D_N$", fontsize=14)
ax2.legend(fontsize=12, loc='lower left')
for a in (ax1, ax2):
    a.axhline(0, color='0.6', lw=0.8)
    a.axvline(x[j], color='0.6', lw=0.8, ls=':')
    a.set_xticks([-1, x[j], 1], ['$-1$', '$x_j$', '$1$'], fontsize=13)
    a.grid(False)
plt.show()
