"""lgwt_np.py - Legendre-Gauss nodes and weights on [a, b].

NumPy version of lgwt.m (written by Greg von Winckel, 2004).

    x, w = lgwt(N, a, b)

returns the N Legendre-Gauss nodes x and weights w on [a, b], so that
sum(f(x)*w) approximates the integral of f over [a, b]. The nodes are the
zeros of the Legendre polynomial P_N, found by Newton's method with the
three-term recurrence. They are returned in decreasing order, as in lgwt.m.
"""
import numpy as np


def lgwt(N, a, b):
    N = N - 1
    N1, N2 = N + 1, N + 2
    xu = np.linspace(-1, 1, N1)
    # Initial guess
    y = np.cos((2*np.arange(N + 1) + 1)*np.pi/(2*N + 2)) + (0.27/N1)*np.sin(np.pi*xu*N/N2)
    L = np.zeros((N1, N2))          # Legendre-Gauss Vandermonde matrix
    y0 = 2.0
    # Newton iteration until the new points are within eps of the old ones
    while np.max(np.abs(y - y0)) > np.finfo(float).eps:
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
