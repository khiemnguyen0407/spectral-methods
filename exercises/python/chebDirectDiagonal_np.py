"""chebDirectDiagonal_np.py - Chebyshev differentiation matrix, explicit diagonal.

NumPy version of chebDirectDiagonal.m (Chapter 7 exercises).

    D, x = chebDirectDiagonal(N)

The same as cheb(N), except that the diagonal entries are taken from the
explicit formulas
    D_00 = (2N^2 + 1)/6,   D_NN = -(2N^2 + 1)/6,
    D_jj = -x_j / (2 (1 - x_j^2)),   j = 1, ..., N-1,
instead of the negative sum of the off-diagonal entries of each row,
D_ii = -sum_{j != i} D_ij, which cheb uses (it is more accurate for large N).

x : the N+1 Chebyshev points x_j = cos(j*pi/N), j = 0, ..., N (from +1 to -1)
D : the (N+1) x (N+1) Chebyshev spectral differentiation matrix, D @ u ~ u'(x)
"""
import numpy as np


def chebDirectDiagonal(N):
    # N = 0: one point x = 1; the interpolant is a constant, so D = 0.
    if N == 0:
        return np.zeros((1, 1)), np.ones(1)
    x = np.cos(np.pi*np.arange(N + 1)/N)                       # Chebyshev grid
    c = np.concatenate(([2.0], np.ones(N - 1), [2.0]))*(-1.0)**np.arange(N + 1)
    dX = x[:, None] - x[None, :]                               # x_i - x_j
    D = np.outer(c, 1/c)/(dX + np.eye(N + 1))                  # off-diagonal entries
    # Diagonal entries according to the direct formulas:
    a = (2*N*N + 1)/6
    np.fill_diagonal(D, np.concatenate(([a], -0.5*x[1:N]/(1 - x[1:N]**2), [-a])))
    return D, x
