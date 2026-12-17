"""p15_np.py - eigenvalue BVP u_xx = lambda u, u(-1) = u(1) = 0.

NumPy version of p15.m (Chapter 7).

The eigenvalues of the stripped matrix D2 (N = 60) approximate the exact
eigenvalues lambda_n = -n^2 pi^2/4, with eigenfunctions sin(n pi (x+1)/2).
Eigenvectors 5, 10, ..., 30 are plotted with their polynomial interpolants;
"ppw" is the number of grid points per wavelength at the centre, 4N/(pi n).
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import BarycentricInterpolator
from cheb_np import cheb

N = 60
D, x = cheb(N)
D2 = D @ D
D2 = D2[1:N, 1:N]                                   # boundary conditions
lam, V = np.linalg.eig(D2)
ii = np.argsort(-lam.real)                          # sort eigenvalues and -vectors
lam = lam[ii].real; V = V[:, ii].real
V = V*np.sign(V[-1])                                # sign: v_{N-1} > 0 (near x = -1)

xx = np.linspace(-1, 1, 501)
fig, axs = plt.subplots(6, 1, figsize=(9, 5.6), layout='constrained', sharex=True)
for ax, j in zip(axs, range(5, 31, 5)):            # plot 6 eigenvectors
    u = np.concatenate(([0], V[:, j-1], [0]))
    uu = BarycentricInterpolator(x, u)(xx)          # polynomial interpolant
    ax.plot(x, u, 'r.', ms=6)
    ax.plot(xx, uu, 'k', lw=1.0)
    ax.text(0.02, 0.97, f'eig {j} = {lam[j-1]*4/np.pi**2:.13f}' + r'$\,\pi^2/4$',
            transform=ax.transAxes, va='top', fontsize=11)
    ax.text(0.85, 0.97, f'{4*N/(np.pi*j):4.1f} ppw', transform=ax.transAxes,
            va='top', fontsize=11)
    ax.set(xlim=(-1, 1), ylim=(-0.3, 0.55), yticks=[-0.2, 0, 0.2]); ax.grid(True)
axs[-1].set_xlabel('$x$')
plt.show()
