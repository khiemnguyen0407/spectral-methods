"""p01_np.py - convergence of second- and fourth-order finite differences.

NumPy version of p01.m (Chapter 1).

For N = 8, 16, ..., 4096 we differentiate u(x) = exp(sin(x)) on the periodic
grid x_j = -pi + j*h, h = 2*pi/N, with the circulant finite-difference
matrices derived in the lecture, and plot the maximum error against N.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import circulant

# For various N, set up grid in [-pi, pi] and function u(x):
Nvec = 2**np.arange(3, 13)
err2, err4 = [], []
for N in Nvec:
    h = 2*np.pi/N
    x = -np.pi + np.arange(1, N + 1)*h
    u = np.exp(np.sin(x))
    uprime = np.cos(x)*u

    # First columns of the circulant differentiation matrices:
    c2 = np.zeros(N); c2[[1, -1]] = [-1/2, 1/2]                    # 2nd order
    c4 = np.zeros(N); c4[[1, 2, -2, -1]] = [-2/3, 1/12, -1/12, 2/3]  # 4th order
    D2 = circulant(c2)/h
    D4 = circulant(c4)/h

    # Maximum error max|D*u - u'|:
    err2.append(np.linalg.norm(D2 @ u - uprime, np.inf))
    err4.append(np.linalg.norm(D4 @ u - uprime, np.inf))

# Plot the function, its derivative and the convergence of both schemes:
fig, ax = plt.subplot_mosaic([['u', 'up'], ['err', 'err']], figsize=(9, 6.5),
                             layout='constrained')
xx = np.linspace(-np.pi, np.pi, 400)
ax['u'].plot(xx, np.exp(np.sin(xx)), 'k')
ax['u'].set(title=r'$u(x) = e^{\sin x}$', xlabel='$x$')
ax['up'].plot(xx, np.cos(xx)*np.exp(np.sin(xx)), 'k')
ax['up'].set(title=r"$u'(x) = \cos x\, e^{\sin x}$", xlabel='$x$')
ax['err'].loglog(Nvec, err2, 's', color='C0', label='2nd order')
ax['err'].loglog(Nvec, err4, 'o', color='C3', label='4th order')
ax['err'].loglog(Nvec, 5.0*Nvec**-2.0, '--', color='C0', label='$N^{-2}$')
ax['err'].loglog(Nvec, 50.0*Nvec**-4.0, '--', color='C3', label='$N^{-4}$')
ax['err'].set(title='Convergence of finite differences', xlabel='$N$',
              ylabel='error')
ax['err'].legend()
for a in ax.values():
    a.grid(True, which='major')
plt.show()
