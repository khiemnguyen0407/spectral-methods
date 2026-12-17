"""p11_np.py - Chebyshev differentiation of a smooth function.

NumPy version of p11.m (Chapter 6).

The function u(x) = exp(x) sin(5x) is sampled at the N+1 Chebyshev points
x_j = cos(j*pi/N) for N = 10 and N = 20 and differentiated with the Chebyshev
differentiation matrix: w = D_N u. We plot u and the error w - u'(x_j).
"""
import numpy as np
import matplotlib.pyplot as plt
from cheb_np import cheb

xx = np.linspace(-1, 1, 201)
uu = np.exp(xx)*np.sin(5*xx)
fig, ax = plt.subplots(2, 2, figsize=(9, 6), layout='constrained')
for row, N in enumerate([10, 20]):
    # The most interesting code: grid, matrix and samples
    D, x = cheb(N)
    u = np.exp(x)*np.sin(5*x)
    ax[row, 0].plot(xx, uu, 'k-', lw=0.8)
    ax[row, 0].plot(x, u, '.', ms=10)
    ax[row, 0].set_title(f'$u(x),\\ N = {N}$')

    # The most interesting code: error of the spectral derivative
    error = D @ u - np.exp(x)*(np.sin(5*x) + 5*np.cos(5*x))
    ax[row, 1].plot(x, error, 'k-', lw=0.8)
    ax[row, 1].plot(x, error, '.', ms=10)
    ax[row, 1].set_title(f"error in $u'(x),\\ N = {N}$")
for a in ax.flat:
    a.grid(True)
plt.show()
