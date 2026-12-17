"""ex72_np.py - linear BVP u_xx + 4 u_x + exp(x) u = sin(8x), u(-1) = u(1) = 0.

NumPy version of ex72.m (Chapter 7 exercises).

Exercise 7.2: solve this boundary value problem numerically.  To ten digits of
accuracy, what is u(0)?  Chebyshev collocation, N = 32: on the interior points
solve L u = f with L = D2 + 4 D + diag(exp(x_j)), where D2 = D_N^2 and D = D_N
are both stripped of their first and last rows and columns (u_0 = u_N = 0).
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import BarycentricInterpolator
# The shared helpers (cheb, chebfft) live in code/python:
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'code' / 'python'))
from cheb_np import cheb

N = 2**5
D, x = cheb(N)
D2 = D @ D
D2 = D2[1:N, 1:N]                                   # boundary conditions
L = D2 + 4*D[1:N, 1:N] + np.diag(np.exp(x[1:N]))
f = np.sin(8*x[1:N])
u = np.linalg.solve(L, f)
u = np.concatenate(([0], u, [0]))

# Curve through the grid values: ex72.m uses spline(x, u, xx); we plot the
# polynomial interpolant, which is the function the spectral method computes.
xx = np.linspace(-1, 1, 201)
uu = BarycentricInterpolator(x, u)(xx)
fig, ax = plt.subplots(figsize=(9, 5), layout='constrained')
ax.plot(x, u, 'r.', ms=12)
ax.plot(xx, uu, 'k', lw=0.8)
ax.text(-0.8, 0.018, f'{len(u)} points', fontsize=14)
ax.text(-0.1, -0.002, f'u(0) = {u[N//2]:16.14f}', fontsize=14)   # x[N//2] = 0
ax.set(xlabel='$x$', title=r'$u_{xx} + 4u_x + e^x u = \sin(8x)$, $u(\pm 1) = 0$')
ax.grid(True)
plt.show()
