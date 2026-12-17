"""cheb_np.py - Chebyshev differentiation matrix and grid.

NumPy version of cheb.m.

    D, x = cheb(N)

x : the N+1 Chebyshev points x_j = cos(j*pi/N), j = 0, ..., N (from +1 to -1)
D : the (N+1) x (N+1) Chebyshev spectral differentiation matrix, D @ u ~ u'(x)
"""
import numpy as np


def cheb(N):
    # N = 0: one point x = 1; the interpolant is a constant, so D = 0.
    if N == 0:
        return np.zeros((1, 1)), np.ones(1)
    x = np.cos(np.pi*np.arange(N + 1)/N)                       # Chebyshev grid
    c = np.concatenate(([2.0], np.ones(N - 1), [2.0]))*(-1.0)**np.arange(N + 1)
    dX = x[:, None] - x[None, :]                               # x_i - x_j
    D = np.outer(c, 1/c)/(dX + np.eye(N + 1))                  # off-diagonal entries
    D = D - np.diag(D.sum(axis=1))                             # diagonal entries
    return D, x
