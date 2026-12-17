"""ex1_torch.py - finite-difference differentiation matrices built with toeplitz.

PyTorch version of ex1.m (Chapter 1 exercises).

Exercise: build the 2nd- and 4th-order finite-difference differentiation
matrices on the periodic grid x_j = -pi + j*h, h = 2*pi/N, as Toeplitz
matrices (first column c, first row r = c[[0, N-1, ..., 1]]), differentiate
u(x) = exp(sin(x)) for N = 8, 16, ..., 4096 and plot the maximum error against
N (expect N^-2 and N^-4).  For N = 16 the discrete derivatives are compared
with u'(x) = exp(sin(x)) cos(x).
"""
import math
import torch
import matplotlib.pyplot as plt

torch.set_default_dtype(torch.float64)        # spectral accuracy needs float64
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def toeplitz(c, r):
    """Toeplitz matrix with first column c and first row r (r[0] is ignored):
    T[i, j] = c[i - j] for i >= j and r[j - i] for j > i."""
    n = len(c)
    vals = torch.cat((r[1:].flip(0), c))
    i = torch.arange(n, device=c.device)
    return vals[i[:, None] - i[None, :] + n - 1]


# Original function and mesh:
Nvec = [2**k for k in range(3, 13)]
error1, error2 = [], []
for N in Nvec:
    h = 2*math.pi/N
    x = -math.pi + torch.arange(1, N + 1, device=device)*h
    u = torch.exp(torch.sin(x))
    uprime = torch.cos(x)*u

    # The most interesting code: 2nd-order differentiation matrix
    c = torch.cat((torch.tensor([0, -1/2]), torch.zeros(N - 3),
                   torch.tensor([1/2]))).to(device)
    r = torch.cat((c[:1], c[1:].flip(0)))            # [c(1); flipud(c(2:end))]
    D2 = (1/h)*toeplitz(c, r)
    # 4th-order differentiation matrix
    c = torch.cat((torch.tensor([0, -2/3, 1/12]), torch.zeros(N - 5),
                   torch.tensor([-1/12, 2/3]))).to(device)
    D4 = (1/h)*toeplitz(c, c[-torch.arange(N) % N])  # c([1, end:-1:2])

    # Maximum error of the numerical derivative (inf-norm):
    error1.append(torch.linalg.norm(D2 @ u - uprime, math.inf).item())  # 2nd order
    error2.append(torch.linalg.norm(D4 @ u - uprime, math.inf).item())  # 4th order

    if N == 2**4:
        R2 = D2; x2 = x; v2 = u
        R4 = D4; x4 = x; v4 = u

# Exact derivative on a fine grid and the discrete derivatives for N = 16:
N = 2**8; h = 2*math.pi/N
xx = -math.pi + torch.arange(1, N + 1)*h
f = torch.exp(torch.sin(xx))*torch.cos(xx)
Nt = torch.tensor(Nvec, dtype=torch.float64)
fig, ax = plt.subplots(2, 2, figsize=(9, 6.5), layout='constrained')
rows = [('2nd', R2, x2, v2, error1, 3e-5), ('4th', R4, x4, v4, error2, 1e-10)]
for row, (order, R, xg, v, err, ytext) in enumerate(rows):
    p = 2*row + 2                                    # order of accuracy
    ax[row, 0].plot(xx, f, 'k-', xg.cpu(), (R @ v).cpu(), 'bo')
    ax[row, 0].set(xlabel='$x$', ylabel='$u_x$',
                   title=rf'$u_x = e^{{\sin x}}\cos x$ ({order} order, $N = 16$)')
    ax[row, 1].loglog(Nvec, err, '.', ms=15)
    ax[row, 1].loglog(Nvec, (1/Nt)**p, 'k--')
    ax[row, 1].text(20, ytext, f'$N^{{-{p}}}$', fontsize=18)
    ax[row, 1].set(xlabel='$N$', ylabel='error',
                   title=f'Convergence of {order}-order finite differences')
for a in ax.flat:
    a.grid(True)
plt.show()
