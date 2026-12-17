"""aliasing.py - two waves whose wavenumbers differ by 2*pi/h agree on the
grid hZ; the aliases k + 2*pi*n/h on the wavenumber axis
(slide "Aliases of a wavenumber")"""
import numpy as np
import matplotlib.pyplot as plt

h = 1.0
k1 = np.pi/4; k2 = k1 + 2*np.pi/h                     # k2 is an alias of k1
xx = np.linspace(-4, 4, 1000); xj = np.arange(-4, 5)*h

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.5, 4),
                               height_ratios=[3, 1.2], layout='constrained')
ax1.plot(xx, np.cos(k2*xx), color='#c62a3d', lw=1.2,
         label=r'$\cos(k_2 x)$, $k_2 = k_1 + 2\pi/h$')
ax1.plot(xx, np.cos(k1*xx), color='#3a32a6', lw=2.5,
         label=r'$\cos(k_1 x)$, $k_1 = \pi/4$')
ax1.plot(xj, np.cos(k1*xj), 'ko', ms=7, zorder=3, label='values on the grid')
ax1.set_xticks(xj, [f'${j:g}$' for j in xj]); ax1.set_yticks([-1, 0, 1])
ax1.set(xlabel=r'$x$  (grid $h\mathbb{Z}$, $h = 1$)', ylim=(-1.3, 1.9))
ax1.legend(ncol=3, loc='upper center', frameon=False, fontsize=11,
           columnspacing=1.2, handlelength=1.5)

n = np.arange(-2, 3)
ax2.axvspan(-np.pi/h, np.pi/h, color='#3a32a6', alpha=0.12)
ax2.axhline(0, color='k', lw=1)
ax2.plot(k1 + 2*np.pi*n/h, 0*n, 'o', color='#c62a3d', ms=7)
ax2.set_xticks(np.pi/h*np.arange(-5, 6, 2),
               [r'$-5\pi/h$', r'$-3\pi/h$', r'$-\pi/h$', r'$\pi/h$',
                r'$3\pi/h$', r'$5\pi/h$'])
ax2.set_yticks([]); ax2.set_xlim(-5.6*np.pi, 5.6*np.pi)
ax2.set_xlabel(r'wavenumber $k$: the aliases $k_1 + 2\pi n/h$ of $k_1$')
for side in ('top', 'right', 'left'):
    ax2.spines[side].set_visible(False)
plt.show()
