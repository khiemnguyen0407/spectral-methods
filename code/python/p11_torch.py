"""p11_torch.py - Chebyshev differentiation of a smooth function.

PyTorch version of p11.m (Chapter 6).

The function u(x) = exp(x) sin(5x) is sampled at the N+1 Chebyshev points
x_j = cos(j*pi/N) for N = 10 and N = 20 and differentiated with the Chebyshev
differentiation matrix: w = D_N u. We plot u and the error w - u'(x_j).
"""
import torch
import matplotlib.pyplot as plt
from cheb_torch import cheb

torch.set_default_dtype(torch.float64)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

xx = torch.linspace(-1, 1, 201)
uu = torch.exp(xx)*torch.sin(5*xx)
fig, ax = plt.subplots(2, 2, figsize=(9, 6), layout='constrained')
for row, N in enumerate([10, 20]):
    # The most interesting code: grid, matrix and samples
    D, x = cheb(N, device=device)
    u = torch.exp(x)*torch.sin(5*x)
    ax[row, 0].plot(xx, uu, 'k-', lw=0.8)
    ax[row, 0].plot(x.cpu(), u.cpu(), '.', ms=10)
    ax[row, 0].set_title(f'$u(x),\\ N = {N}$')

    # The most interesting code: error of the spectral derivative
    error = D @ u - torch.exp(x)*(torch.sin(5*x) + 5*torch.cos(5*x))
    ax[row, 1].plot(x.cpu(), error.cpu(), 'k-', lw=0.8)
    ax[row, 1].plot(x.cpu(), error.cpu(), '.', ms=10)
    ax[row, 1].set_title(f"error in $u'(x),\\ N = {N}$")
for a in ax.flat:
    a.grid(True)
plt.show()
