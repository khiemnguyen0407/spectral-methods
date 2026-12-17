"""p02_torch.py - convergence of the periodic spectral method.

PyTorch version of p02.m (Chapter 1).

The fourth-order finite-difference matrix of p01 is compared with the
spectral differentiation matrix, whose first column is
    c_0 = 0,   c_k = (1/2) (-1)^k cot(k h/2),   k = 1, ..., N-1.
Both are circulant.  The test function is u(x) = exp(sin(x)) on [-pi, pi].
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


# Fourth-order finite differences, N = 8, 16, ..., 4096:
Nfd = [2**k for k in range(3, 13)]
err_fd = []
for N in Nfd:
    h = 2*math.pi/N
    x = -math.pi + torch.arange(1, N + 1, device=device)*h
    u = torch.exp(torch.sin(x))
    uprime = torch.cos(x)*u
    c4 = torch.zeros(N, device=device)
    c4[[1, 2, -2, -1]] = torch.tensor([-2/3, 1/12, -1/12, 2/3], device=device)
    D = circulant(c4)/h
    err_fd.append(torch.linalg.norm(D @ u - uprime, math.inf).item())

# Spectral differentiation, N = 2, 4, ..., 100 (N even):
Nsp = list(range(2, 101, 2))
err_sp = []
for N in Nsp:
    h = 2*math.pi/N
    x = -math.pi + torch.arange(1, N + 1, device=device)*h
    u = torch.exp(torch.sin(x))
    uprime = torch.cos(x)*u
    k = torch.arange(1, N, device=device)
    column = torch.cat((torch.zeros(1, device=device),
                        0.5*(-1.0)**k/torch.tan(k*h/2)))
    D = circulant(column)
    err_sp.append(torch.linalg.norm(D @ u - uprime, math.inf).item())

# Plot both convergence curves:
Nt = torch.tensor(Nfd, dtype=torch.float64)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2), layout='constrained')
ax1.loglog(Nfd, err_fd, 'o', color='C3')
ax1.loglog(Nfd, 50.0*Nt**-4.0, '--', color='C3')
ax1.text(40, 1e-9, '$N^{-4}$', fontsize=14, color='C3')
ax1.set(title='Convergence of 4th-order finite differences', xlabel='$N$',
        ylabel='error')
ax2.loglog(Nsp, err_sp, 'o', color='k')
ax2.set(title='Convergence of spectral differentiation', xlabel='$N$',
        ylabel='error')
for a in (ax1, ax2):
    a.grid(True, which='major')
    a.set_ylim(1e-16, 1e1)
plt.show()
