"""periodic_sinc.py - the periodic sinc function S_N(x), the band-limited
interpolant of the periodic delta, compared with the sinc function S_h(x) of
Chapter 2 (slide "The periodic sinc function")"""
import numpy as np
import matplotlib.pyplot as plt

N = 16; h = 2*np.pi/N
xx = np.linspace(-np.pi, np.pi, 1000)                # even count: avoids x = 0
SN = np.sin(np.pi*xx/h)/((2*np.pi/h)*np.tan(xx/2))
Sh = np.sin(np.pi*xx/h)/(np.pi*xx/h)
xj = h*np.arange(-N//2 + 1, N//2 + 1)
fig, ax = plt.subplots(figsize=(4.6, 3.4))
ax.plot(xx, Sh, '--', color='0.6', lw=1.5, label=r'$S_h(x)$ (Ch. 2)')
ax.plot(xx, SN, color='#3a32a6', lw=2, label=r'$S_N(x)$')
ax.plot(xj, (xj == 0).astype(float), 'o', color='#c62a3d', ms=6,
        label=r'$\delta_j$')
ax.axhline(0, color='0.6', lw=0.8)
ax.set_xticks([-np.pi, 0, np.pi], [r'$-\pi$', '$0$', r'$\pi$'])
ax.set_title(f'$N = {N}$', fontsize=12)
for side in ('top', 'right'):
    ax.spines[side].set_visible(False)
ax.legend(loc='upper left', fontsize=11, frameon=False)
plt.tight_layout()
plt.show()
