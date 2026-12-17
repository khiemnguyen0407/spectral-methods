"""lgwt_torch.py - Legendre-Gauss nodes and weights on [a, b].

PyTorch version of lgwt.m (written by Greg von Winckel, 2004).

    x, w = lgwt(N, a, b, device=None)

returns the N Legendre-Gauss nodes x and weights w on [a, b], so that
sum(f(x)*w) approximates the integral of f over [a, b]. The nodes are the
zeros of the Legendre polynomial P_N, found by Newton's method with the
three-term recurrence. They are returned in decreasing order, as in lgwt.m.
"""
import math
import torch


def lgwt(N, a, b, device=None):
    dtype = torch.float64
    N = N - 1
    N1, N2 = N + 1, N + 2
    xu = torch.linspace(-1, 1, N1, dtype=dtype, device=device)
    # Initial guess
    k = torch.arange(N + 1, dtype=dtype, device=device)
    y = torch.cos((2*k + 1)*math.pi/(2*N + 2)) + (0.27/N1)*torch.sin(math.pi*xu*N/N2)
    L = torch.zeros(N1, N2, dtype=dtype, device=device)   # Legendre-Gauss Vandermonde
    y0 = torch.full_like(y, 2.0)
    eps = torch.finfo(dtype).eps
    # Newton iteration until the new points are within eps of the old ones
    while torch.max(torch.abs(y - y0)) > eps:
        L[:, 0] = 1.0
        L[:, 1] = y
        for k in range(2, N1 + 1):
            L[:, k] = ((2*k - 1)*y*L[:, k - 1] - (k - 1)*L[:, k - 2])/k
        Lp = N2*(L[:, N1 - 1] - y*L[:, N2 - 1])/(1 - y**2)    # derivative P'_{N+1}
        y0 = y
        y = y0 - L[:, N2 - 1]/Lp
    x = (a*(1 - y) + b*(1 + y))/2                             # map [-1, 1] -> [a, b]
    w = (b - a)/((1 - y**2)*Lp**2)*(N2/N1)**2                 # weights
    return x, w
