"""cheb_levels.py - level curves of the Chebyshev potential
phi(z) = log(|z + sqrt(z^2 - 1)|/2): ellipses with foci -1 and 1
(slide "Level curves of the Chebyshev potential")"""
import numpy as np
import matplotlib.pyplot as plt

t = np.linspace(0, 2*np.pi, 400)
fig, ax = plt.subplots(figsize=(5.6, 3.9))
for R in [1.45, 1.8, 2.25, 2.8]:                    # R = a + b = |z + sqrt(z^2-1)|
    a, b = (R + 1/R)/2, (R - 1/R)/2               # semi-axes of the ellipse
    ax.plot(a*np.cos(t), b*np.sin(t), color='#3a32a6', lw=1.3)
    ax.text(a*np.cos(0.9), b*np.sin(0.9), rf'$\phi = \log({R:g}/2)$',
            fontsize=12, color='#3a32a6', ha='left', va='bottom',
            bbox=dict(fc='white', ec='none', pad=0.5))
ax.plot([-1, 1], [0, 0], color='#c62a3d', lw=3.5)
ax.plot([-1, 1], [0, 0], 'ko', ms=5)
ax.text(0, -0.06, r'$\phi = -\log 2$', color='#c62a3d', ha='center',
        va='top', fontsize=14)
ax.text(-0.95, 0.04, '$-1$', ha='left', va='bottom', fontsize=13)
ax.text(0.95, 0.04, '$1$', ha='right', va='bottom', fontsize=13)
ax.set_aspect('equal')
ax.axis('off')
plt.tight_layout()
plt.show()
