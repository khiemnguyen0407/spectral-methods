"""p33_torch.py - linear BVP u_xx = exp(4x), u'(-1) = 0, u(1) = 0.

PyTorch version of p33.m (Chapter 13).

The Neumann condition at x_N = -1 is imposed by replacing the last row of D2
by the last row of D (u'(x_N) = 0). Option 1 (Trefethen) removes u_0 = u(1) = 0
from the system; option 2 (Khiem Nguyen) keeps it and replaces the first row
by the Dirichlet equation u_0 = 0, so that the full vector u is computed.
Exact solution: u = (exp(4x) - 4 exp(-4) (x - 1) - exp(4))/16.
"""
import math
import torch
import matplotlib.pyplot as plt
from cheb_torch import cheb

torch.set_default_dtype(torch.float64)        # spectral accuracy needs float64
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def polyfitval(x, u, xx):
    """polyval(polyfit(x,u,N),xx) with N = len(x)-1: the interpolating
    polynomial in the monomial basis (Vandermonde system; fine for small N)."""
    p = torch.arange(len(x), device=x.device)
    return (xx[:, None]**p) @ torch.linalg.solve(x[:, None]**p, u)


# Generate the differentiation matrix.
N = 16
D, x = cheb(N, device=device)
D2 = D @ D

option = 2
zero = torch.zeros(1, device=device)
if option == 1:
    # Neumann condition: first-derivative row at the leftmost grid point.
    D2[N, :] = D[N, :]
    # The interior grid points use the second-derivative rows as normal.
    D2 = D2[1:N+1, 1:N+1]
    f = torch.exp(4*x[1:N])
    u = torch.linalg.solve(D2, torch.cat((f, zero)))    # u_1, ..., u_N
    u = torch.cat((zero, u))                            # add boundary value
elif option == 2:
    D2[N, :] = D[N, :]                                  # Neumann condition
    D2[0, :] = 0; D2[0, 0] = 1                          # Dirichlet: u_0 = 0
    f = torch.cat((zero, torch.exp(4*x[1:-1]), zero))
    u = torch.linalg.solve(D2, f)                       # full solution vector

# Visualization:
fig, ax = plt.subplots(figsize=(9, 5), layout='constrained')
ax.plot(x.cpu(), u.cpu(), 'o', mfc='0.5', mew=1.5)
xx = torch.linspace(-1, 1, 101, device=device)
uu = polyfitval(x, u, xx)                            # numerical solution
ax.plot(xx.cpu(), uu.cpu(), 'k', lw=0.8)
exact = (torch.exp(4*xx) - 4*math.exp(-4)*(xx - 1) - math.exp(4))/16
err = torch.linalg.norm(uu - exact, math.inf).item()
ax.set(xlim=(-1, 1), ylim=(-4, 0), xlabel='$x$', ylabel='$u$')
ax.set_title(f'max err = {err:.5g}', fontsize=14)
ax.grid(True)
plt.show()
