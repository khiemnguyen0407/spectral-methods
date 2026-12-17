"""ex101_np.py - eigenvalues of L = diag(c) D versus those of D (Fourier).

NumPy version of ex101.m (Chapter 10 exercises).

Exercise 10.1. The stability analysis of Program 6, u_t + c(x) u_x = 0 on
[0, 2*pi] (periodic) with c(x) = 1/5 + sin^2(x - 1), freezes the coefficient
and assumes that the largest eigenvalue of the discretization is
max c = 6/5 times that of u_t + u_x = 0. How true is this? With the Fourier
differentiation matrix D, the operator of u_t + u_x = 0 is D (up to sign) and
that of u_t + c(x) u_x = 0 is L = diag(c) D. We compare the moduli of their
eigenvalues for N = 64, 128, 256, 512.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import toeplitz

Nvec = 2**np.arange(6, 10)
maxratio = []
fig, axs = plt.subplots(2, 2, figsize=(9, 6), layout='constrained')
for N, ax in zip(Nvec, axs.flat):
    # Eigenvalues of the differentiation matrix D.
    h = 2*np.pi/N
    x = h*np.arange(1, N + 1)
    column = np.concatenate(([0], 0.5*(-1.0)**np.arange(1, N)
                                  /np.tan(np.arange(1, N)*h/2)))
    D = toeplitz(column, column[np.r_[0, N - 1:0:-1]])
    lambdaD = np.linalg.eigvals(D)

    # Eigenvalues of the operator of u_t + c(x) u_x = 0, c = 1/5 + sin^2(x-1).
    # Strictly, u_t = -c(x) u_x gives L = -diag(c) D, but L and -L have the
    # same eigenvalue moduli, so L = diag(c) D (from u_t = c(x) u_x) will do.
    c = 1/5 + np.sin(x - 1)**2
    L = np.diag(c) @ D
    lambdaL = np.linalg.eigvals(L)

    # Ratio between the moduli of the eigenvalues of L and D. Bug fix: ex101.m
    # divides the two lists in the arbitrary order returned by eig. Here both
    # are sorted by decreasing modulus (k-th largest over k-th largest), and
    # the double eigenvalue 0 of both matrices (constant and sawtooth modes),
    # which gives the meaningless ratio 0/0, is dropped.
    absL = np.sort(np.abs(lambdaL))[::-1][:N - 2]
    absD = np.sort(np.abs(lambdaD))[::-1][:N - 2]
    ratio = absL/absD
    maxratio.append(ratio.max())
    ax.plot(ratio, 'k.-', lw=0.8, ms=3)
    ax.axhline(6/5, color='C3', ls='--', lw=1)
    ax.set(title=f'$N = {N}$: maximum ratio {ratio.max():.4f}', ylim=(0, 1.3),
           xlabel='index of the eigenvalue (by decreasing modulus)',
           ylabel=r'$|\lambda_L| \,/\, |\lambda_D|$')
    ax.grid(True)
fig.suptitle('Ratio between the moduli of the eigenvalues of $L$ and $D$ '
             '(dashed: 6/5)')
plt.show()
