"""aliasing.py - on a grid with N = 8 points, the waves with wavenumbers k = 1
and k = 1 + N take the same values (slide "Why the wavenumbers are bounded")"""
import numpy as np
import matplotlib.pyplot as plt

N = 8; h = 2*np.pi/N; x = h*np.arange(1, N + 1)
xx = np.linspace(0, 2*np.pi, 800)
fig, ax = plt.subplots(figsize=(4.6, 3.4))
ax.plot(xx, np.cos((1 + N)*xx), color='#c62a3d', lw=1, label=r'$\cos 9x$')
ax.plot(xx, np.cos(xx), color='#3a32a6', lw=2.5, label=r'$\cos x$')
ax.plot(x, np.cos(x), 'ko', ms=7, label='grid values')
ax.set_xticks([0, np.pi, 2*np.pi], ['$0$', r'$\pi$', r'$2\pi$'])
ax.set_yticks([-1, 0, 1])
ax.set_title(f'$N = {N}$: $k = 1$ and $k = 1 + N$ agree on the grid',
             fontsize=12)
for side in ('top', 'right'):
    ax.spines[side].set_visible(False)
ax.legend(loc='lower center', fontsize=11, ncol=3, frameon=False,
          bbox_to_anchor=(0.5, -0.38))
plt.tight_layout()
plt.show()
