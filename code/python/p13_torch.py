"""p13_torch.py - linear BVP u_xx = f(x), u(-1) = u(1) = 0: spectral method vs. FEM.

PyTorch version of p13.m (Chapter 7).

Two right-hand sides, f = exp(4x) and f = x^3, with exact solutions
(exp(4x) - x sinh 4 - cosh 4)/16 and (x^5 - x)/20.  Spectral method: solve
D2 v = f on the interior Chebyshev points, D2 = stripped D_N^2, N = 64.
FEM: linear elements on N+1 equispaced nodes, K u = -F.  Errors are measured
at the nodes and, through each method's interpolant, on a fine grid.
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


def linterp(xx, p, u):
    """Piecewise-linear interpolant through (p_i, u_i), p increasing."""
    i = torch.searchsorted(p, xx).clamp(1, len(p) - 1)
    t = (xx - p[i - 1])/(p[i] - p[i - 1])
    return (1 - t)*u[i - 1] + t*u[i]


def gauss_legendre(n):
    """Gauss-Legendre nodes and weights on [-1, 1] (Golub-Welsch algorithm)."""
    j = torch.arange(1, n, device=device)
    r, V = torch.linalg.eigh(torch.diag(j/torch.sqrt(4.0*j**2 - 1), 1), UPLO='U')
    return r, 2*V[0]**2


fs = [lambda x: torch.exp(4*x), lambda x: x**3]           # right-hand sides
exact = [lambda x: (torch.exp(4*x) - math.sinh(4)*x - math.cosh(4))/16,
         lambda x: (x**5 - x)/20]
labels = [r'$(e^{4x} - x\sinh 4 - \cosh 4)/16$', r'$(x^5 - x)/20$']

# Spectral method: N = 64, unknowns at the interior points x_1, ..., x_{N-1}
N = 64
D, x = cheb(N, device=device)
D2 = D @ D
D2 = D2[1:N, 1:N]                                    # boundary conditions
u_sp = torch.zeros(2, N + 1, device=device)          # u = 0 at x = 1 and x = -1
for i, f in enumerate(fs):
    u_sp[i, 1:N] = torch.linalg.solve(D2, f(x[1:N]))

# FEM: nElements = N linear elements, nDof = N+1 equispaced nodes p
nDof = N + 1; nElements = N
p = torch.linspace(-1, 1, nDof, device=device); h = 2/nElements
r, wq = gauss_legendre(10)                           # Gauss rule on [-1, 1]
shape = torch.stack((0.5*(1 - r), 0.5*(1 + r)))      # hat functions on [-1, 1]
k = torch.zeros(nDof, nDof, device=device)           # stiffness matrix
F = torch.zeros(nDof, 2, device=device)              # load vectors
ke = torch.tensor([[1.0, -1.0], [-1.0, 1.0]], device=device)/h
for e in range(nElements):
    k[e:e+2, e:e+2] += ke
    xe = 0.5*(1 - r)*p[e] + 0.5*(1 + r)*p[e+1]       # Gauss points in element e
    for i, f in enumerate(fs):
        F[e:e+2, i] += h/2*shape @ (-wq*f(xe))       # integral of -f(x) phi(x)
u_fem = torch.zeros(2, nDof, device=device)          # u = 0 at both ends
u_fem[:, 1:-1] = torch.linalg.solve(k[1:-1, 1:-1], F[1:-1]).T   # active dofs

# Max errors at the nodes and on a fine grid (spectral: polynomial interpolant,
# FEM: piecewise-linear interpolant), and plot:
xx = torch.linspace(-1, 1, 201, device=device)
err = torch.zeros(2, 2, 2)                           # [f, method, nodes/fine]
fig, ax = plt.subplots(2, 2, figsize=(9, 4.8), layout='constrained', sharex=True)
for i in range(2):
    for m, (xg, ug) in enumerate([(x, u_sp[i]), (p, u_fem[i])]):
        uu = interp_matrix(x, xx) @ ug if m == 0 else linterp(xx, p, ug)
        err[i, m, 0] = (ug - exact[i](xg)).abs().max()
        err[i, m, 1] = (uu - exact[i](xx)).abs().max()
        ax[i, m].plot(xx.cpu(), exact[i](xx).cpu(), 'k', lw=0.8, label=labels[i])
        ax[i, m].plot(xg.cpu(), ug.cpu(), 'r.', ms=6)
        ax[i, m].set_title(f"{['spectral', 'FEM'][m]}, {nDof} points\nmax err: "
                           f"nodes {err[i, m, 0]:.1e}, fine grid {err[i, m, 1]:.1e}",
                           fontsize=11)
        ax[i, m].legend(loc=['upper center', 'upper right'][i], fontsize=10)
        ax[i, m].grid(True)
ax[1, 0].set_xlabel('$x$'); ax[1, 1].set_xlabel('$x$')
plt.show()
