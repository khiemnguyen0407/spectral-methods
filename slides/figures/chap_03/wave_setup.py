"""wave_setup.py - wave speed c(x) and initial pulse u(x, 0) of the
variable-coefficient wave equation (slide "A first application")"""
import numpy as np
import matplotlib.pyplot as plt

xx = np.linspace(0, 2*np.pi, 1000)
fig, ax = plt.subplots(figsize=(4.6, 3.4))
ax.plot(xx, 1/5 + np.sin(xx - 1)**2, color='#3a32a6', lw=2,
        label=r'$c(x) = \frac{1}{5} + \sin^2(x - 1)$')
ax.plot(xx, np.exp(-100*(xx - 1)**2), color='#c62a3d', lw=2,
        label=r'$u(x, 0) = e^{-100(x - 1)^2}$')
ax.set_xticks([0, 1, np.pi, 2*np.pi], ['$0$', '$1$', r'$\pi$', r'$2\pi$'])
ax.set_ylim(0, 1.75)
for side in ('top', 'right'):
    ax.spines[side].set_visible(False)
ax.legend(loc='upper center', fontsize=11, frameon=False)
plt.tight_layout()
plt.show()
