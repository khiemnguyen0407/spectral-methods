"""p09_np.py - interpolation in equispaced, Chebyshev and Gauss points.

NumPy version of p09.m (Chapter 5).

The Runge function u(x) = 1/(1 + 16 x^2) is interpolated by a polynomial of
degree N = 32 in three sets of N + 1 points in [-1, 1], using the Lagrange form
p(x) = sum_j u_j l_j(x),  l_j(x) = prod_{k != j} (x - x_k)/(x_j - x_k).
"""
import numpy as np
import matplotlib.pyplot as plt
from lgwt_np import lgwt

N = 32
xx = np.linspace(-1, 1, 1001)
fig, axs = plt.subplots(3, 1, figsize=(9, 6.5), layout='constrained')
for i in range(3):
    if i == 0:
        s = 'equispaced points'
        x = -1 + 2*np.arange(N + 1)/N
    if i == 1:
        s = 'Chebyshev points'
        x = np.cos(np.pi*np.arange(N + 1)/N)
    if i == 2:
        s = 'Gauss points'          # N-1 Legendre-Gauss nodes, plus -1 and 1
        x, _ = lgwt(N - 1, -1, 1)
        x = np.concatenate(([-1.0], x, [1.0]))
    u = 1/(1 + 16*x**2)
    v = 1/(1 + 16*xx**2)

    # Evaluate the Lagrange polynomials l_j(xx) explicitly (polyfit would
    # solve an ill-conditioned Vandermonde system for the coefficients):
    shape_val = np.ones((len(u), len(xx)))
    for j in range(len(u)):
        for k in range(len(u)):
            if k != j:
                shape_val[j, :] *= (xx - x[k])/(x[j] - x[k])
    q = u @ shape_val                         # interpolant at the points xx

    axs[i].plot(x, u, '.', markersize=10)
    axs[i].plot(xx, q, 'k', linewidth=0.8)
    axs[i].axis([-1.1, 1.1, -1, 1.5])
    axs[i].set_title(s)
    error = np.linalg.norm(v - q, np.inf)
    axs[i].text(-0.5, -0.5, f'max error = {error:.4g}')
plt.show()
