"""sawtooth.py - the highest mode e^{iNx/2}: real part cos(Nx/2) through the
sawtooth (-1)^j with zero slope, imaginary part sin(Nx/2) zero at the grid
points but with slope +-N/2 there (slide "Trouble with the highest wavenumber")"""
import numpy as np
import matplotlib.pyplot as plt

N = 8; h = 2*np.pi/N; x = h*np.arange(1, N + 1)
xx = np.linspace(0, 2*np.pi, 800)
fig, ax = plt.subplots(figsize=(4.6, 3.3))
ax.plot(xx, np.cos(N*xx/2), color='#3a32a6', lw=2,
        label=r'$\cos(Nx/2) = \mathrm{Re}\,e^{iNx/2}$')
ax.plot(xx, np.sin(N*xx/2), '--', color='#c62a3d', lw=2,
        label=r'$\sin(Nx/2) = \mathrm{Im}\,e^{iNx/2}$')
ax.plot(x, (-1.0)**np.arange(1, N + 1), 'ko', ms=7, label='data $(-1)^j$')
ax.axhline(0, color='0.6', lw=0.8)
ax.set_xticks([0, np.pi, 2*np.pi], ['$0$', r'$\pi$', r'$2\pi$'])
ax.set_yticks([-1, 0, 1]); ax.set_ylim(-1.3, 2.3)
for side in ('top', 'right'):
    ax.spines[side].set_visible(False)
ax.legend(loc='upper center', fontsize=11, frameon=False)
plt.tight_layout()
plt.show()
