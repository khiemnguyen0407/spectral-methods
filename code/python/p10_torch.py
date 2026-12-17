"""p10_torch.py - polynomials and corresponding equipotential curves.

PyTorch version of p10.m (Chapter 6).

For N = 16 we form the monic polynomial p(z) = (z - x_0)(z - x_1)...(z - x_N)
whose roots are the N+1 equispaced or Chebyshev points in [-1, 1]. We plot
p(x) on [-1, 1] and the level curves |p(z)| = 10^-4, ..., 10^0 in the complex
plane: the equipotential curves of unit charges placed at the points.
"""
import math
import torch
import matplotlib.pyplot as plt

torch.set_default_dtype(torch.float64)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def poly(r):
    """Coefficients (highest power first) of the monic polynomial with roots r."""
    c = torch.ones(1, device=r.device)
    for rk in r:                          # multiply by (z - rk)
        c = torch.cat((c, c.new_zeros(1))) - rk*torch.cat((c.new_zeros(1), c))
    return c


def polyval(p, z):
    """Value at z of the polynomial with coefficients p (Horner's rule)."""
    q = torch.zeros_like(z)
    for pk in p:
        q = q*z + pk
    return q


N = 16
j = torch.arange(N + 1, device=device)
fig, ax = plt.subplots(2, 2, figsize=(9, 6.5), layout='constrained')
for i in range(2):
    if i == 0: s = 'equispaced points'; x = -1 + 2*j/N
    if i == 1: s = 'Chebyshev points'; x = torch.cos(math.pi*j/N)
    p = poly(x)                           # coefficients of the monic polynomial

    # Plot p(x) over [-1, 1]:
    y = torch.linspace(-1, 1, 401, device=device)
    q = polyval(p, y)
    ax[i, 0].plot(x.cpu(), 0*x.cpu(), 'o', mfc='0.5', mec='k', ms=5)
    ax[i, 0].plot(y.cpu(), q.cpu(), 'k-', lw=0.8)
    ax[i, 0].set(xticks=[-1, -0.5, 0, 0.5, 1], title=s)
    ax[i, 0].grid(True)

    # Plot equipotential curves:
    ax[i, 1].plot(x.cpu(), 0*x.cpu(), 'o', mfc='0.5', mec='k', ms=5)
    xgrid = torch.linspace(-1.4, 1.4, 101, device=device)
    ygrid = torch.linspace(-1.12, 1.12, 101, device=device)
    xx, yy = torch.meshgrid(xgrid, ygrid, indexing='xy')
    zz = torch.complex(xx, yy)
    pp = polyval(p, zz); levels = [10.0**k for k in range(-4, 1)]
    ax[i, 1].contour(xx.cpu(), yy.cpu(), pp.abs().cpu(), levels, colors='k',
                     linewidths=0.8)
    ax[i, 1].set(xlim=(-1.4, 1.4), ylim=(-1.12, 1.12), aspect='equal', title=s)
plt.show()
