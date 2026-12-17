"""ex101_torch.py - eigenvalues of L = diag(c) D versus those of D (Fourier).

PyTorch version of ex101.m (Chapter 10 exercises).

Exercise 10.1. The stability analysis of Program 6, u_t + c(x) u_x = 0 on
[0, 2*pi] (periodic) with c(x) = 1/5 + sin^2(x - 1), freezes the coefficient
and assumes that the largest eigenvalue of the discretization is
max c = 6/5 times that of u_t + u_x = 0. How true is this? With the Fourier
differentiation matrix D, the operator of u_t + u_x = 0 is D (up to sign) and
that of u_t + c(x) u_x = 0 is L = diag(c) D. We compare the moduli of their
eigenvalues for N = 64, 128, 256, 512.
"""
import math
import torch
import matplotlib.pyplot as plt

torch.set_default_dtype(torch.float64)        # spectral accuracy needs float64
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def toeplitz(c, r):
    """Toeplitz matrix, first column c and first row r (r[0] is ignored)."""
    n = len(c)
    i = torch.arange(n, device=c.device)
    vals = torch.cat((r[1:].flip(0), c))      # diagonals -(n-1), ..., n-1
    return vals[i[:, None] - i[None, :] + n - 1]


Nvec = [2**k for k in range(6, 10)]
maxratio = []
fig, axs = plt.subplots(2, 2, figsize=(9, 6), layout='constrained')
for N, ax in zip(Nvec, axs.flat):
    # Eigenvalues of the differentiation matrix D.
    h = 2*math.pi/N
    x = h*torch.arange(1, N + 1, device=device)
    k = torch.arange(1, N, device=device)
    column = torch.cat((torch.zeros(1, device=device),
                        0.5*(-1.0)**k/torch.tan(k*h/2)))
    D = toeplitz(column, column.flip(0).roll(1))   # row: column([1 N:-1:2])
    lambdaD = torch.linalg.eigvals(D)

    # Eigenvalues of the operator of u_t + c(x) u_x = 0, c = 1/5 + sin^2(x-1).
    # Strictly, u_t = -c(x) u_x gives L = -diag(c) D, but L and -L have the
    # same eigenvalue moduli, so L = diag(c) D (from u_t = c(x) u_x) will do.
    c = 1/5 + torch.sin(x - 1)**2
    L = torch.diag(c) @ D
    lambdaL = torch.linalg.eigvals(L)

    # Ratio between the moduli of the eigenvalues of L and D. Bug fix: ex101.m
    # divides the two lists in the arbitrary order returned by eig. Here both
    # are sorted by decreasing modulus (k-th largest over k-th largest), and
    # the double eigenvalue 0 of both matrices (constant and sawtooth modes),
    # which gives the meaningless ratio 0/0, is dropped.
    absL = lambdaL.abs().sort(descending=True).values[:N - 2]
    absD = lambdaD.abs().sort(descending=True).values[:N - 2]
    ratio = (absL/absD).cpu()
    maxratio.append(ratio.max().item())
    ax.plot(ratio, 'k.-', lw=0.8, ms=3)
    ax.axhline(6/5, color='C3', ls='--', lw=1)
    ax.set(title=f'$N = {N}$: maximum ratio {maxratio[-1]:.4f}', ylim=(0, 1.3),
           xlabel='index of the eigenvalue (by decreasing modulus)',
           ylabel=r'$|\lambda_L| \,/\, |\lambda_D|$')
    ax.grid(True)
fig.suptitle('Ratio between the moduli of the eigenvalues of $L$ and $D$ '
             '(dashed: 6/5)')
plt.show()
