"""cheb_polys.py - the Chebyshev polynomials T_0, ..., T_4 on [-1, 1],
computed as T_n(x) = cos(n arccos x)  (slide "Chebyshev polynomials")"""
import numpy as np
import matplotlib.pyplot as plt

x = np.linspace(-1, 1, 400)
fig, ax = plt.subplots(figsize=(4.6, 3.8))
for n in range(5):
    ax.plot(x, np.cos(n*np.arccos(x)), lw=2, label=f'$T_{n}$')
ax.set(xlabel='$x$', xlim=(-1, 1), ylim=(-1.1, 1.1))
ax.grid(True)
ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), fontsize=12, ncol=5,
          frameon=False, handlelength=1.2, columnspacing=1.0)
plt.tight_layout()
plt.show()
