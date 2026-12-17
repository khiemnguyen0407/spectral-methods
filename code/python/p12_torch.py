"""p12_torch.py - accuracy of Chebyshev spectral differentiation.

PyTorch version of p12.m (Chapter 6). Compare with Program 7, the periodic case.

For N = 1, ..., 50 we differentiate four functions of increasing smoothness
with the Chebyshev matrix D_N and record the maximum error on the grid:
|x|^3 (third derivative of bounded variation), exp(-x^-2) (C-infinity),
1/(1 + x^2) (analytic in a neighbourhood of [-1, 1]) and x^10 (polynomial).
"""
import math
import torch
import matplotlib.pyplot as plt
from cheb_torch import cheb

torch.set_default_dtype(torch.float64)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Compute derivatives for various values of N:
Nmax = 50; E = torch.zeros(4, Nmax)
for N in range(1, Nmax + 1):
    D, x = cheb(N, device=device)
    v = x.abs()**3; vprime = 3*x*x.abs()             # 3rd derivative in BV
    E[0, N-1] = torch.linalg.norm(D @ v - vprime, math.inf).item()
    v = torch.exp(-x**-2.0); vprime = 2*v/x**3      # C-infinity
    E[1, N-1] = torch.linalg.norm(D @ v - vprime, math.inf).item()
    v = 1/(1 + x**2); vprime = -2*x*v**2            # analytic in [-1, 1]
    E[2, N-1] = torch.linalg.norm(D @ v - vprime, math.inf).item()
    v = x**10; vprime = 10*x**9                     # polynomial
    E[3, N-1] = torch.linalg.norm(D @ v - vprime, math.inf).item()

# Plot results:
titles = [r'$|x|^3$', r'$\exp(-x^{-2})$', r'$1/(1+x^2)$', r'$x^{10}$']
fig, ax = plt.subplots(2, 2, figsize=(9, 6), layout='constrained')
for iplot, a in enumerate(ax.flat):
    a.semilogy(range(1, Nmax + 1), E[iplot], 'k-', lw=0.8)
    a.semilogy(range(1, Nmax + 1), E[iplot], '.', ms=8)
    a.set(xlim=(0, Nmax), ylim=(1e-16, 1e3), xticks=range(0, Nmax + 1, 10),
          yticks=[10.0**k for k in range(-15, 1, 5)], xlabel='$N$',
          ylabel='error', title=titles[iplot])
    a.grid(True)
plt.show()
