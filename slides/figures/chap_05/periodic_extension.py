"""periodic_extension.py - periodic extensions of two functions on [-1, 1]
(slide "First idea: pretend the function is periodic")"""
import numpy as np
import matplotlib.pyplot as plt

funcs = [(lambda x: np.exp(-40*x**2), r'$u(x) = e^{-40x^2}$: smooth extension'),
         (lambda x: np.exp(x), r'$u(x) = e^{x}$: jumps at $x = \pm 1$')]
fig, axs = plt.subplots(1, 2, figsize=(9, 2.6), layout='constrained')
for ax, (u, title) in zip(axs, funcs):
    for m in (-2, 0, 2):                       # copies on [-3, -1], [-1, 1], [1, 3]
        xx = np.linspace(-1, 1, 300)
        style = dict(color='#3a32a6', lw=2.5) if m == 0 else \
            dict(color='0.6', lw=1.5, ls='--')
        ax.plot(xx + m, u(xx), **style)
    ax.axvspan(-1, 1, color='#f3f2fc', zorder=0)
    ax.set_xticks([-3, -1, 1, 3])
    ax.set_title(title, fontsize=13)
    ax.set_yticks([])
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
plt.show()
