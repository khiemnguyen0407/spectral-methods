"""ex72_torch.py - linear BVP u_xx + 4 u_x + exp(x) u = sin(8x), u(-1) = u(1) = 0.

PyTorch version of ex72.m (Chapter 7 exercises).

Exercise 7.2: solve this boundary value problem numerically.  To ten digits of
accuracy, what is u(0)?  Chebyshev collocation, N = 32: on the interior points
solve L u = f with L = D2 + 4 D + diag(exp(x_j)), where D2 = D_N^2 and D = D_N
are both stripped of their first and last rows and columns (u_0 = u_N = 0).
"""
import sys
from pathlib import Path
import torch
import matplotlib.pyplot as plt
# The shared helpers (cheb, chebfft) live in code/python:
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'code' / 'python'))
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


N = 2**5
D, x = cheb(N, device=device)
D2 = D @ D
D2 = D2[1:N, 1:N]                                   # boundary conditions
L = D2 + 4*D[1:N, 1:N] + torch.diag(torch.exp(x[1:N]))
f = torch.sin(8*x[1:N])
u = torch.linalg.solve(L, f)
zero = torch.zeros(1, device=device)
u = torch.cat((zero, u, zero))

# Curve through the grid values: ex72.m uses spline(x, u, xx); we plot the
# polynomial interpolant, which is the function the spectral method computes.
xx = torch.linspace(-1, 1, 201, device=device)
uu = interp_matrix(x, xx) @ u
fig, ax = plt.subplots(figsize=(9, 5), layout='constrained')
ax.plot(x.cpu(), u.cpu(), 'r.', ms=12)
ax.plot(xx.cpu(), uu.cpu(), 'k', lw=0.8)
ax.text(-0.8, 0.018, f'{len(u)} points', fontsize=14)
ax.text(-0.1, -0.002, f'u(0) = {u[N//2]:16.14f}', fontsize=14)   # x[N//2] = 0
ax.set(xlabel='$x$', title=r'$u_{xx} + 4u_x + e^x u = \sin(8x)$, $u(\pm 1) = 0$')
ax.grid(True)
plt.show()
