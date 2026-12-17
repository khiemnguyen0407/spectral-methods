"""sinc.py - the sinc function S_h(x) = sin(pi x/h)/(pi x/h) interpolates the
Kronecker delta; its translate S_h(x - x_2) interpolates delta^2
(slide "The sinc function")"""
import numpy as np
import matplotlib.pyplot as plt

h = 1.0
xx = np.linspace(-5.5, 5.5, 1000); xj = np.arange(-5, 6)*h
S = lambda x: np.sinc(x/h)                     # np.sinc(t) = sin(pi t)/(pi t)

fig, ax = plt.subplots(figsize=(6, 3.8), layout='constrained')
ax.axhline(0, color='0.6', lw=0.8)
ax.plot(xx, S(xx - 2*h), '--', color='#c62a3d', lw=1.8, label='$S_h(x - x_2)$')
ax.plot(xx, S(xx), color='#3a32a6', lw=2.2, label='$S_h(x)$')
ax.plot(xj, S(xj), 'ko', ms=6, zorder=3)
ax.plot(2*h, 1, 'o', color='#c62a3d', ms=6, zorder=3)
ax.set_xticks(xj, [f'$x_{{{j}}}$' for j in range(-5, 6)], fontsize=12)
ax.set_yticks([0, 1]); ax.set_ylim(-0.35, 1.25)
ax.legend(frameon=False, fontsize=13, loc='upper left')
for side in ('top', 'right'):
    ax.spines[side].set_visible(False)
plt.show()
