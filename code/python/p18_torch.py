"""p18_torch.py - Chebyshev differentiation via the FFT (compare p11).

PyTorch version of p18.m (Chapter 8).

f(x) = exp(x) sin(5x) is sampled at the Chebyshev points x_j = cos(j pi/N),
j = 0, ..., N, and differentiated with chebfft (FFT in theta = arccos x,
O(N log N) work) instead of the matrix D_N.  We plot f and the error in f'.
"""
import math
import torch
import matplotlib.pyplot as plt
from chebfft_torch import chebfft

torch.set_default_dtype(torch.float64)        # spectral accuracy needs float64
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

xx = torch.linspace(-1, 1, 201)
ff = torch.exp(xx)*torch.sin(5*xx)
fig, ax = plt.subplots(2, 2, figsize=(9, 6), layout='constrained')
for row, N in enumerate([10, 20]):
    # Plot the function.  (p18.m's "option 2" grid cos(pi*linspace(0,1,N))
    # has only N points; we use the N+1 points x_0, ..., x_N of the lecture.)
    x = torch.cos(math.pi*torch.arange(N + 1, device=device)/N)
    f = torch.exp(x)*torch.sin(5*x)
    ax[row, 0].plot(xx, ff, 'k', lw=0.8)
    ax[row, 0].plot(x.cpu(), f.cpu(), '.', ms=10)
    ax[row, 0].set_title(f'$f(x)$, $N = {N}$')

    # Plot the error of the derivative.
    error = chebfft(f) - torch.exp(x)*(torch.sin(5*x) + 5*torch.cos(5*x))
    ax[row, 1].plot(x.cpu(), error.cpu(), 'k', lw=0.8)
    ax[row, 1].plot(x.cpu(), error.cpu(), '.', ms=10)
    ax[row, 1].set_title(f"error in $f'(x)$, $N = {N}$")
for a in ax.flat:
    a.grid(True)
plt.show()
