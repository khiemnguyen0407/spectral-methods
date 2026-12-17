"""p15_torch.py - eigenvalue BVP u_xx = lambda u, u(-1) = u(1) = 0.

PyTorch version of p15.m (Chapter 7).

The eigenvalues of the stripped matrix D2 (N = 60) approximate the exact
eigenvalues lambda_n = -n^2 pi^2/4, with eigenfunctions sin(n pi (x+1)/2).
Eigenvectors 5, 10, ..., 30 are plotted with their polynomial interpolants;
"ppw" is the number of grid points per wavelength at the centre, 4N/(pi n).
"""
import math
import torch
import matplotlib.pyplot as plt
from cheb_torch import cheb

torch.set_default_dtype(torch.float64)        # spectral accuracy needs float64
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def interp_matrix(x, xf):
    """Matrix P such that P @ u = p(xf), p the polynomial through (x_j, u_j) at
    the Chebyshev points x (barycentric formula: weights (-1)^j, halved at ends)."""
    w = (-1.0)**torch.arange(len(x), device=x.device); w[0] /= 2; w[-1] /= 2
    d = xf[:, None] - x[None, :]
    hit = d == 0                                     # xf coincides with a node
    P = w/torch.where(hit, 1.0, d)
    P = torch.where(hit.any(1, keepdim=True), hit.to(P.dtype), P)
    return P/P.sum(1, keepdim=True)


N = 60
D, x = cheb(N, device=device)
D2 = D @ D
D2 = D2[1:N, 1:N]                                   # boundary conditions
lam, V = torch.linalg.eig(D2)                       # complex in general
ii = torch.argsort(-lam.real)                       # sort eigenvalues and -vectors
lam = lam[ii].real; V = V[:, ii].real
V = V*torch.sign(V[-1])                             # sign: v_{N-1} > 0 (near x = -1)

xx = torch.linspace(-1, 1, 501, device=device)
zero = torch.zeros(1, device=device)
fig, axs = plt.subplots(6, 1, figsize=(9, 5.6), layout='constrained', sharex=True)
for ax, j in zip(axs, range(5, 31, 5)):            # plot 6 eigenvectors
    u = torch.cat((zero, V[:, j-1], zero))
    uu = interp_matrix(x, xx) @ u                   # polynomial interpolant
    ax.plot(x.cpu(), u.cpu(), 'r.', ms=6)
    ax.plot(xx.cpu(), uu.cpu(), 'k', lw=1.0)
    ax.text(0.02, 0.97, f'eig {j} = {lam[j-1]*4/math.pi**2:.13f}' + r'$\,\pi^2/4$',
            transform=ax.transAxes, va='top', fontsize=11)
    ax.text(0.85, 0.97, f'{4*N/(math.pi*j):4.1f} ppw', transform=ax.transAxes,
            va='top', fontsize=11)
    ax.set(xlim=(-1, 1), ylim=(-0.3, 0.55), yticks=[-0.2, 0, 0.2]); ax.grid(True)
axs[-1].set_xlabel('$x$')
plt.show()
