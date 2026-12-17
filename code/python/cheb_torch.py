"""cheb_torch.py - Chebyshev differentiation matrix and grid.

PyTorch version of cheb.m.

    D, x = cheb(N, device=None)

x : the N+1 Chebyshev points x_j = cos(j*pi/N), j = 0, ..., N (from +1 to -1)
D : the (N+1) x (N+1) Chebyshev spectral differentiation matrix, D @ u ~ u'(x)
"""
import math
import torch


def cheb(N, device=None):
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
    D = D - torch.diag(D.sum(dim=1))                           # diagonal entries
    return D, x
