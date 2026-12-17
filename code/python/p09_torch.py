"""p09_torch.py - interpolation in equispaced, Chebyshev and Gauss points.

PyTorch version of p09.m (Chapter 5).

The Runge function u(x) = 1/(1 + 16 x^2) is interpolated by a polynomial of
degree N = 32 in three sets of N + 1 points in [-1, 1], using the Lagrange form
p(x) = sum_j u_j l_j(x),  l_j(x) = prod_{k != j} (x - x_k)/(x_j - x_k).
"""
import math
import torch
import matplotlib.pyplot as plt
from lgwt_torch import lgwt

torch.set_default_dtype(torch.float64)        # spectral accuracy needs float64
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

N = 32
xx = torch.linspace(-1, 1, 1001, device=device)
fig, axs = plt.subplots(3, 1, figsize=(9, 6.5), layout='constrained')
for i in range(3):
    if i == 0:
        s = 'equispaced points'
        x = -1 + 2*torch.arange(N + 1, device=device)/N
    if i == 1:
        s = 'Chebyshev points'
        x = torch.cos(math.pi*torch.arange(N + 1, device=device)/N)
    if i == 2:
        s = 'Gauss points'          # N-1 Legendre-Gauss nodes, plus -1 and 1
        x, _ = lgwt(N - 1, -1, 1, device=device)
        one = torch.ones(1, device=device)
        x = torch.cat((-one, x, one))
    u = 1/(1 + 16*x**2)
    v = 1/(1 + 16*xx**2)

    # Evaluate the Lagrange polynomials l_j(xx) explicitly (polyfit would
    # solve an ill-conditioned Vandermonde system for the coefficients):
    shape_val = torch.ones(len(u), len(xx), device=device)
    for j in range(len(u)):
        for k in range(len(u)):
            if k != j:
                shape_val[j, :] *= (xx - x[k])/(x[j] - x[k])
    q = u @ shape_val                         # interpolant at the points xx

    axs[i].plot(x.cpu(), u.cpu(), '.', markersize=10)
    axs[i].plot(xx.cpu(), q.cpu(), 'k', linewidth=0.8)
    axs[i].axis([-1.1, 1.1, -1, 1.5])
    axs[i].set_title(s)
    error = torch.linalg.norm(v - q, math.inf).item()
    axs[i].text(-0.5, -0.5, f'max error = {error:.4g}')
plt.show()
