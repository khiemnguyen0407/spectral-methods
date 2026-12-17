"""cheb_points.py - Chebyshev points x_j = cos(j*pi/N) as projections of
equispaced points on the upper unit semicircle, N = 8  (slide "From Chapter 5
to Chapter 6")"""
import numpy as np
import matplotlib.pyplot as plt

N = 8
theta = np.pi*np.arange(N + 1)/N
x = np.cos(theta)
t = np.linspace(0, np.pi, 200)

fig, ax = plt.subplots(figsize=(4.8, 3.0))
ax.plot(np.cos(t), np.sin(t), color='0.6', lw=1.5)
ax.plot([-1.08, 1.08], [0, 0], color='0.3', lw=1)
for xj, tj in zip(x, theta):
    ax.plot([xj, xj], [0, np.sin(tj)], ':', color='#3a32a6', lw=1.2)
ax.plot(np.cos(theta), np.sin(theta), 'o', color='0.45', ms=5)
ax.plot(x, 0*x, 'o', color='#c62a3d', ms=7)
ax.text(1.0, -0.12, '$x_0 = 1$', ha='center', va='top', fontsize=13)
ax.text(-1.0, -0.12, '$x_N = -1$', ha='center', va='top', fontsize=13)
tt = np.linspace(0, theta[2], 30)                 # angle theta_2 = 2 pi/N
ax.plot([0, np.cos(theta[2])], [0, np.sin(theta[2])], color='0.6', lw=1)
ax.plot(0.22*np.cos(tt), 0.22*np.sin(tt), color='0.3', lw=1)
ax.text(0.27, 0.07, r'$\theta_2$', fontsize=12, color='0.3')
ax.set_title(r'$x_j = \cos\theta_j, \quad \theta_j = j\pi/N$', fontsize=14)
ax.set_aspect('equal'); ax.axis('off')
ax.set_xlim(-1.25, 1.25); ax.set_ylim(-0.3, 1.08)
plt.tight_layout()
plt.show()
