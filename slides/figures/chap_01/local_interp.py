"""fig_local_interp.py - local quadratic interpolant p_j through three grid
points and its slope w_j = p_j'(x_j)  (slide "Local interpolation and differentiation")"""
import numpy as np
import matplotlib.pyplot as plt

u = lambda x: np.exp(np.sin(x))
h, xj = 0.7, 0.4
xs = xj + h*np.array([-1, 0, 1]); us = u(xs)       # x_{j-1}, x_j, x_{j+1}
p = np.polyfit(xs, us, 2)                          # quadratic p_j through 3 points
slope = np.polyval(np.polyder(p), xj)              # w_j = p_j'(x_j)

xx = np.linspace(xj - 1.5*h, xj + 1.5*h, 200)
xt = np.linspace(xj - 0.8*h, xj + 0.8*h, 2)
fig, ax = plt.subplots(figsize=(4.6, 3.6))
ax.plot(xx, u(xx), color='0.65', lw=3, label='$u(x)$')
ax.plot(xx, np.polyval(p, xx), color='#3a32a6', lw=2, label='$p_j(x)$')
ax.plot(xt, us[1] + slope*(xt - xj), '--', color='#c62a3d', lw=2,
        label="slope $w_j = p_j'(x_j)$")
ax.plot(xs, us, 'ko', ms=7)
ax.set_xticks(xs, ['$x_{j-1}$', '$x_j$', '$x_{j+1}$'], fontsize=16)
ax.set_yticks([])
for side in ('top', 'right'):
    ax.spines[side].set_visible(False)
ax.legend(frameon=False, fontsize=13, loc='upper left')
plt.show()
