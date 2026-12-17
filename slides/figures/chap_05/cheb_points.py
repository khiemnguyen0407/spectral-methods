"""cheb_points.py - Chebyshev points x_j = cos(j pi/N) as projections of
equispaced points on the upper unit semicircle  (slide "Chebyshev points")"""
import numpy as np
import matplotlib.pyplot as plt

N = 12
theta = np.pi*np.arange(N + 1)/N
x = np.cos(theta)
t = np.linspace(0, np.pi, 300)

fig, ax = plt.subplots(figsize=(6.4, 3.6))
ax.plot(np.cos(t), np.sin(t), color='0.6', lw=1.5)
ax.plot([-1.1, 1.1], [0, 0], color='k', lw=1)
for xj, tj in zip(x, theta):
    ax.plot([xj, xj], [0, np.sin(tj)], '--', color='0.55', lw=1)
for j in (2, 3):                                  # angle pi/N between two radii
    ax.plot([0, x[j]], [0, np.sin(theta[j])], color='#3a32a6', lw=1)
ta = np.linspace(theta[2], theta[3], 30)
ax.plot(0.35*np.cos(ta), 0.35*np.sin(ta), color='#3a32a6', lw=1)
ax.text(0.40*np.cos(0.62), 0.40*np.sin(0.62), r'$\pi/N$', fontsize=16,
        color='#3a32a6', va='center')
ax.plot(x, np.sin(theta), 'o', color='#3a32a6', ms=6)
ax.plot(x, 0*x, 'o', color='#c62a3d', ms=7)
for j, lab in [(0, '$x_0 = 1$'), (N//2, '$x_{N/2} = 0$'), (N, '$x_N = -1$')]:
    ax.text(x[j], -0.1, lab, ha='center', va='top', fontsize=16, color='#c62a3d')
ax.set_aspect('equal')
ax.axis('off')
ax.set_xlim(-1.2, 1.2)
ax.set_ylim(-0.3, 1.08)
plt.tight_layout()
plt.show()
