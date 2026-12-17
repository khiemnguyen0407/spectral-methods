"""p32_np.py - linear BVP u_xx = exp(4x), u(-1) = 0, u(1) = 1.

NumPy version of p32.m (Chapter 13).

Option 1: the substitution u = v + (1 + x)/2 gives v_xx = exp(4x) with
v(-1) = v(1) = 0, solved as in p13 by deleting the boundary rows/columns of
D2. Option 2: solve for u directly, replacing the first and last rows of D2 by
the boundary equations u_0 = 1, u_N = 0 (recall x_0 = 1, x_N = -1).
Exact solution: u = (exp(4x) - x sinh(4) - cosh(4))/16 + (1 + x)/2.
"""
import numpy as np
import matplotlib.pyplot as plt
from cheb_np import cheb

# Generate the differentiation matrix.
N = 16
D, x = cheb(N)
D2 = D @ D

# Option for choosing the method of solver.
option = 1
if option == 1:
    D2 = D2[1:N, 1:N]
    f = np.exp(4*x[1:N])
    u = np.linalg.solve(D2, f)
    u = np.concatenate(([0], u, [0])) + 0.5*(x + 1)
elif option == 2:
    firstRow = np.concatenate(([1], np.zeros(N)))
    lastRow = np.concatenate((np.zeros(N), [1]))
    L = np.vstack((firstRow, D2[1:N, :], lastRow))
    f = np.concatenate(([1], np.exp(4*x[1:N]), [0]))   # right-hand side
    u = np.linalg.solve(L, f)

# Plot the solution, its interpolant and the error:
fig, ax = plt.subplots(figsize=(9, 5), layout='constrained')
ax.plot(x, u, '.', ms=16)
xx = np.linspace(-1, 1, 201)
uu = np.polyval(np.polyfit(x, u, N), xx)
ax.plot(xx, uu, 'k', lw=0.8)
u_exact = (np.exp(4*xx) - np.sinh(4)*xx - np.cosh(4))/16 + 0.5*(xx + 1)
err = np.linalg.norm(uu - u_exact, np.inf)
ax.set(xlim=(-1, 1), ylim=(-2.5, 1.01), xlabel='$x$', ylabel='$u$')
ax.set_title(f'max err = {err:.5g}', fontsize=14)
ax.grid(True)
plt.show()
