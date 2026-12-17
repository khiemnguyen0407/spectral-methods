"""p02_np.py - convergence of the periodic spectral method.

NumPy version of p02.m (Chapter 1).

The fourth-order finite-difference matrix of p01 is compared with the
spectral differentiation matrix, whose first column is
    c_0 = 0,   c_k = (1/2) (-1)^k cot(k h/2),   k = 1, ..., N-1.
Both are circulant.  The test function is u(x) = exp(sin(x)) on [-pi, pi].
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import circulant

# Fourth-order finite differences, N = 8, 16, ..., 4096:
Nfd = 2**np.arange(3, 13)
err_fd = []
for N in Nfd:
    h = 2*np.pi/N
    x = -np.pi + np.arange(1, N + 1)*h
    u = np.exp(np.sin(x))
    uprime = np.cos(x)*u
    c4 = np.zeros(N); c4[[1, 2, -2, -1]] = [-2/3, 1/12, -1/12, 2/3]
    D = circulant(c4)/h
    err_fd.append(np.linalg.norm(D @ u - uprime, np.inf))

# Spectral differentiation, N = 2, 4, ..., 100 (N even):
Nsp = np.arange(2, 101, 2)
err_sp = []
for N in Nsp:
    h = 2*np.pi/N
    x = -np.pi + np.arange(1, N + 1)*h
    u = np.exp(np.sin(x))
    uprime = np.cos(x)*u
    k = np.arange(1, N)
    column = np.concatenate(([0.0], 0.5*(-1.0)**k/np.tan(k*h/2)))
    D = circulant(column)
    err_sp.append(np.linalg.norm(D @ u - uprime, np.inf))

# Plot both convergence curves:
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2), layout='constrained')
ax1.loglog(Nfd, err_fd, 'o', color='C3')
ax1.loglog(Nfd, 50.0*Nfd**-4.0, '--', color='C3')
ax1.text(40, 1e-9, '$N^{-4}$', fontsize=14, color='C3')
ax1.set(title='Convergence of 4th-order finite differences', xlabel='$N$',
        ylabel='error')
ax2.loglog(Nsp, err_sp, 'o', color='k')
ax2.set(title='Convergence of spectral differentiation', xlabel='$N$',
        ylabel='error')
for a in (ax1, ax2):
    a.grid(True, which='major')
    a.set_ylim(1e-16, 1e1)
plt.show()
