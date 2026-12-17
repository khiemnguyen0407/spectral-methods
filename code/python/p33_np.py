"""p33_np.py - linear BVP u_xx = exp(4x), u'(-1) = 0, u(1) = 0.

NumPy version of p33.m (Chapter 13).

The Neumann condition at x_N = -1 is imposed by replacing the last row of D2
by the last row of D (u'(x_N) = 0). Option 1 (Trefethen) removes u_0 = u(1) = 0
from the system; option 2 (Khiem Nguyen) keeps it and replaces the first row
by the Dirichlet equation u_0 = 0, so that the full vector u is computed.
Exact solution: u = (exp(4x) - 4 exp(-4) (x - 1) - exp(4))/16.
"""
import numpy as np
import matplotlib.pyplot as plt
from cheb_np import cheb

# Generate the differentiation matrix.
N = 16
D, x = cheb(N)
D2 = D @ D

option = 2
if option == 1:
    # Neumann condition: first-derivative row at the leftmost grid point.
    D2[N, :] = D[N, :]
    # The interior grid points use the second-derivative rows as normal.
    D2 = D2[1:N+1, 1:N+1]
    f = np.exp(4*x[1:N])
    u = np.linalg.solve(D2, np.concatenate((f, [0])))   # u_1, ..., u_N
    u = np.concatenate(([0], u))                        # add boundary value
elif option == 2:
    D2[N, :] = D[N, :]                                  # Neumann condition
    D2[0, :] = np.concatenate(([1], np.zeros(N)))       # Dirichlet: u_0 = 0
    f = np.concatenate(([0], np.exp(4*x[1:-1]), [0]))
    u = np.linalg.solve(D2, f)                          # full solution vector

# Visualization:
fig, ax = plt.subplots(figsize=(9, 5), layout='constrained')
ax.plot(x, u, 'o', mfc='0.5', mew=1.5)
xx = np.linspace(-1, 1, 101)
uu = np.polyval(np.polyfit(x, u, N), xx)             # numerical solution
ax.plot(xx, uu, 'k', lw=0.8)
exact = (np.exp(4*xx) - 4*np.exp(-4)*(xx - 1) - np.exp(4))/16
err = np.linalg.norm(uu - exact, np.inf)
ax.set(xlim=(-1, 1), ylim=(-4, 0), xlabel='$x$', ylabel='$u$')
ax.set_title(f'max err = {err:.5g}', fontsize=14)
ax.grid(True)
plt.show()
