"""p32_torch.py - linear BVP u_xx = exp(4x), u(-1) = 0, u(1) = 1.

PyTorch version of p32.m (Chapter 13).

Option 1: the substitution u = v + (1 + x)/2 gives v_xx = exp(4x) with
v(-1) = v(1) = 0, solved as in p13 by deleting the boundary rows/columns of
D2. Option 2: solve for u directly, replacing the first and last rows of D2 by
the boundary equations u_0 = 1, u_N = 0 (recall x_0 = 1, x_N = -1).
Exact solution: u = (exp(4x) - x sinh(4) - cosh(4))/16 + (1 + x)/2.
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

# Option for choosing the method of solver.
option = 1
zero = torch.zeros(1, device=device); one = torch.ones(1, device=device)
if option == 1:
    D2 = D2[1:N, 1:N]
    f = torch.exp(4*x[1:N])
    u = torch.linalg.solve(D2, f)
    u = torch.cat((zero, u, zero)) + 0.5*(x + 1)
elif option == 2:
    firstRow = torch.cat((one, torch.zeros(N, device=device)))
    lastRow = torch.cat((torch.zeros(N, device=device), one))
    L = torch.vstack((firstRow, D2[1:N, :], lastRow))
    f = torch.cat((one, torch.exp(4*x[1:N]), zero))        # right-hand side
    u = torch.linalg.solve(L, f)

# Plot the solution, its interpolant and the error:
fig, ax = plt.subplots(figsize=(9, 5), layout='constrained')
ax.plot(x.cpu(), u.cpu(), '.', ms=16)
xx = torch.linspace(-1, 1, 201, device=device)
uu = polyfitval(x, u, xx)
ax.plot(xx.cpu(), uu.cpu(), 'k', lw=0.8)
u_exact = (torch.exp(4*xx) - math.sinh(4)*xx - math.cosh(4))/16 + 0.5*(xx + 1)
err = torch.linalg.norm(uu - u_exact, math.inf).item()
ax.set(xlim=(-1, 1), ylim=(-2.5, 1.01), xlabel='$x$', ylabel='$u$')
ax.set_title(f'max err = {err:.5g}', fontsize=14)
ax.grid(True)
plt.show()
