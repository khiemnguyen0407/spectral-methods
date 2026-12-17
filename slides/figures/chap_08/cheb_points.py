"""cheb_points.py - equispaced angles theta_j = j pi/N on the unit circle
(2N-th roots of unity) project onto the Chebyshev points x_j = cos(theta_j)
(slide "Interpolation points")"""
import numpy as np
import matplotlib.pyplot as plt

blue, red = '#3a32a6', '#c62a3d'
N = 8
th = np.arange(2*N)*np.pi/N                        # theta_j, j = 0, ..., 2N-1
s = np.linspace(0, 2*np.pi, 300)
fig, ax = plt.subplots(figsize=(6.4, 4.0))
ax.plot(np.cos(s), np.sin(s), color='0.75', lw=1.5)
ax.plot([-1.15, 1.15], [0, 0], color='0.4', lw=1)
for t in th[:N + 1]:
    ax.plot([np.cos(t)]*2, [np.sin(t), 0], ':', color=red, lw=1.2)
ax.plot(np.cos(th[:N + 1]), np.sin(th[:N + 1]), 'o', color=blue, ms=7,
        label=r'$z_j = e^{i\theta_j},\ 0 \leq j \leq N$')
ax.plot(np.cos(th[N + 1:]), np.sin(th[N + 1:]), 'o', mfc='w', mec=blue, ms=7,
        label=r'$\bar z_j = z_{2N-j}$')
ax.plot(np.cos(th[:N + 1]), 0*th[:N + 1], 'o', color=red, ms=7,
        label=r'$x_j = \cos\theta_j$')
ax.set_aspect('equal'); ax.axis('off')
ax.set(xlim=(-1.2, 2.6), ylim=(-1.1, 1.1))
ax.legend(loc='center right', frameon=False, fontsize=13)
ax.set_title(f'$N = {N}$', fontsize=14)
plt.tight_layout()
plt.show()
