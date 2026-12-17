"""p01_torch.py - convergence of second- and fourth-order finite differences.

PyTorch version of p01.m (Chapter 1).

For N = 8, 16, ..., 4096 we differentiate u(x) = exp(sin(x)) on the periodic
grid x_j = -pi + j*h, h = 2*pi/N, with the circulant finite-difference
matrices derived in the lecture, and plot the maximum error against N.
"""
import math
import torch
import matplotlib.pyplot as plt

torch.set_default_dtype(torch.float64)        # spectral accuracy needs float64
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def circulant(c):
    """Circulant matrix with first column c: C[i, j] = c[(i - j) mod N]."""
    i = torch.arange(len(c), device=c.device)
    return c[(i[:, None] - i[None, :]) % len(c)]


# For various N, set up grid in [-pi, pi] and function u(x):
Nvec = [2**k for k in range(3, 13)]
err2, err4 = [], []
for N in Nvec:
    h = 2*math.pi/N
    x = -math.pi + torch.arange(1, N + 1, device=device)*h
    u = torch.exp(torch.sin(x))
    uprime = torch.cos(x)*u

    # First columns of the circulant differentiation matrices:
    c2 = torch.zeros(N, device=device)
    c2[[1, -1]] = torch.tensor([-1/2, 1/2], device=device)        # 2nd order
    c4 = torch.zeros(N, device=device)
    c4[[1, 2, -2, -1]] = torch.tensor([-2/3, 1/12, -1/12, 2/3],
                                      device=device)              # 4th order
    D2 = circulant(c2)/h
    D4 = circulant(c4)/h

    # Maximum error max|D*u - u'|:
    err2.append(torch.linalg.norm(D2 @ u - uprime, math.inf).item())
    err4.append(torch.linalg.norm(D4 @ u - uprime, math.inf).item())

# Plot the function, its derivative and the convergence of both schemes:
Nt = torch.tensor(Nvec, dtype=torch.float64)
fig, ax = plt.subplot_mosaic([['u', 'up'], ['err', 'err']], figsize=(9, 6.5),
                             layout='constrained')
xx = torch.linspace(-math.pi, math.pi, 400)
ax['u'].plot(xx, torch.exp(torch.sin(xx)), 'k')
ax['u'].set(title=r'$u(x) = e^{\sin x}$', xlabel='$x$')
ax['up'].plot(xx, torch.cos(xx)*torch.exp(torch.sin(xx)), 'k')
ax['up'].set(title=r"$u'(x) = \cos x\, e^{\sin x}$", xlabel='$x$')
ax['err'].loglog(Nvec, err2, 's', color='C0', label='2nd order')
ax['err'].loglog(Nvec, err4, 'o', color='C3', label='4th order')
ax['err'].loglog(Nvec, 5.0*Nt**-2.0, '--', color='C0', label='$N^{-2}$')
ax['err'].loglog(Nvec, 50.0*Nt**-4.0, '--', color='C3', label='$N^{-4}$')
ax['err'].set(title='Convergence of finite differences', xlabel='$N$',
              ylabel='error')
ax['err'].legend()
for a in ax.values():
    a.grid(True, which='major')
plt.show()
