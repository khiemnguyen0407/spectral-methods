"""ex9_torch.py - eigenvalues of D_N and of diag(c) D_N (Program 6's operator).

PyTorch version of ex9.m (Chapter 3 exercises).

Exercise 9: for N = 64, 128, 256, 512 compare the eigenvalues of the periodic
spectral differentiation matrix D_N (eigenvalues ik, |k| < N/2) with those of
L = diag(c) D_N, the discretisation of the operator in u_t + c(x) u_x = 0 with
c(x) = 1/5 + sin^2(x-1) (Program 6).  The ratio |lambda_L|/|lambda_D| equals
2*pi / int_0^{2*pi} dx/c(x) = sqrt(6)/5 = 0.49 for the well-resolved modes and
approaches max c = 6/5 for the largest eigenvalues, so the leap-frog time step
of Program 6 must be about 5/6 of the one for u_t + u_x = 0.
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


Nvec = [2**k for k in range(6, 10)]
maxratio = []
fig, axs = plt.subplots(2, 2, figsize=(9, 6), layout='constrained')
for i, N in enumerate(Nvec):
    # Eigenvalues of the differentiation matrix D:
    h = 2*math.pi/N
    x = h*torch.arange(1, N + 1, device=device)
    j = torch.arange(1, N, device=device)
    column = torch.cat((torch.zeros(1, device=device),
                        0.5*(-1.0)**j/torch.tan(j*h/2)))
    D = toeplitz(column, column[-torch.arange(N) % N])  # column([1 N:-1:2])
    lambdaD = torch.linalg.eigvals(D)

    # Eigenvalues of the operator of u_t + c(x) u_x = 0, c(x) = 1/5 + sin^2(x-1).
    # Strictly, u_t = -c(x) u_x gives L = -diag(c) D, but L and -L have the
    # same eigenvalue moduli, which is all we need.
    c = 1/5 + torch.sin(x - 1)**2
    L = torch.diag(c) @ D
    lambdaL = torch.linalg.eigvals(L)

    # Ratio between the moduli of the eigenvalues of L and D.  Bug fix: ex9.m
    # divides the two lists in the (arbitrary) order returned by eig; we sort
    # the moduli and drop the two zero eigenvalues (constants and the sawtooth
    # (-1)^j span the null space of D and of L).
    absD = torch.sort(lambdaD.abs()).values[2:]
    absL = torch.sort(lambdaL.abs()).values[2:]
    ratio = absL/absD
    maxratio.append(ratio.max().item())                 # should be about 6/5

    ax = axs.flat[i]
    ax.plot(torch.arange(3, N + 1), ratio.cpu())
    ax.axhline(6/5, color='k', ls='--', lw=0.8)
    ax.text(N/4, 0.75, f'$N = {N}$\nmaximum ratio: {maxratio[-1]:.4f}', fontsize=12)
    ax.set(xlabel='index of the eigenvalue (sorted by modulus)',
           ylabel=r'$|\lambda_L| \,/\, |\lambda_D|$', ylim=(0.4, 1.3))
    ax.grid(True)
fig.suptitle('Ratio between the moduli of the eigenvalues of $L$ and $D$ '
             '(dashed: max $c$ = 6/5)')
plt.show()
