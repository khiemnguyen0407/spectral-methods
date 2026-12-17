"""chebDirectDiagonal_torch.py - Chebyshev differentiation matrix, explicit diagonal.

PyTorch version of chebDirectDiagonal.m (Chapter 7 exercises).

    D, x = chebDirectDiagonal(N, device=None)

The same as cheb(N), except that the diagonal entries are taken from the
explicit formulas
    D_00 = (2N^2 + 1)/6,   D_NN = -(2N^2 + 1)/6,
    D_jj = -x_j / (2 (1 - x_j^2)),   j = 1, ..., N-1,
instead of the negative sum of the off-diagonal entries of each row,
D_ii = -sum_{j != i} D_ij, which cheb uses (it is more accurate for large N).

x : the N+1 Chebyshev points x_j = cos(j*pi/N), j = 0, ..., N (from +1 to -1)
D : the (N+1) x (N+1) Chebyshev spectral differentiation matrix, D @ u ~ u'(x)
"""
import math
import torch


def chebDirectDiagonal(N, device=None):
    dtype = torch.float64
    # N = 0: one point x = 1; the interpolant is a constant, so D = 0.
    if N == 0:
        return (torch.zeros(1, 1, dtype=dtype, device=device),
                torch.ones(1, dtype=dtype, device=device))
    j = torch.arange(N + 1, dtype=dtype, device=device)
    x = torch.cos(math.pi*j/N)                                 # Chebyshev grid
    c = torch.ones(N + 1, dtype=dtype, device=device)
    c[0] = c[N] = 2.0
    c = c*(-1.0)**j
    dX = x[:, None] - x[None, :]                               # x_i - x_j
    I = torch.eye(N + 1, dtype=dtype, device=device)
    D = torch.outer(c, 1/c)/(dX + I)                           # off-diagonal entries
    # Diagonal entries according to the direct formulas:
    a = (2*N*N + 1)/6
    D.diagonal()[:] = torch.cat((x.new_tensor([a]), -0.5*x[1:N]/(1 - x[1:N]**2),
                                 x.new_tensor([-a])))
    return D, x
