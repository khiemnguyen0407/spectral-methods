"""runge_regions.py - level curves of the potentials for equispaced and
Chebyshev points and the poles z = +-i/4 of u(x) = 1/(1 + 16x^2)
(slide "Example: the Runge function revisited")"""
import numpy as np
import matplotlib.pyplot as plt

X, Y = np.meshgrid(np.linspace(-1.6, 1.6, 641), np.linspace(-0.9, 0.9, 361))
Z = X + 1j*Y
with np.errstate(divide='ignore', invalid='ignore'):
    phi_eq = -1 + 0.5*np.real((Z + 1)*np.log(Z + 1) - (Z - 1)*np.log(Z - 1))
s = np.sqrt(Z**2 - 1)
phi_ch = np.log(np.maximum(np.abs(Z + s), np.abs(Z - s))/2)

pole = 0.25j
z_eq = -1 + np.log(2)                             # phi_eq on the curve through +-1
z_ch = np.log((1 + np.sqrt(17))/8)                # phi_ch on the ellipse through +-i/4
cases = [('equispaced points', phi_eq, z_eq, r'$\phi = -1 + \log 2$'),
         ('Chebyshev points', phi_ch, z_ch, r'$\phi = \phi(i/4)$')]
fig, axs = plt.subplots(2, 1, figsize=(4.8, 5.0), layout='constrained')
for ax, (title, phi, crit, lab) in zip(axs, cases):
    ax.contour(X, Y, phi, levels=np.linspace(-0.9, 0.5, 15), colors='0.7',
               linewidths=0.8, linestyles='solid')
    ax.contour(X, Y, phi, levels=[crit], colors='#c62a3d', linewidths=2,
               linestyles='solid')
    ax.plot([-1, 1], [0, 0], color='k', lw=2.5)
    ax.plot([0, 0], [pole.imag, -pole.imag], 'x', color='#3a32a6', ms=9, mew=2.5)
    ax.text(0.1, 0.27, r'$\pm i/4$', color='#3a32a6', fontsize=14, va='bottom')
    ax.text(0, -0.8, lab, color='#c62a3d', ha='center', fontsize=14)
    ax.set_title(title, fontsize=14)
    ax.set_aspect('equal')
    ax.set_xticks([-1, 0, 1]); ax.set_yticks([-0.5, 0, 0.5])
plt.show()
