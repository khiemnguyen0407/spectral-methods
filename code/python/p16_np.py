"""p16_np.py - Poisson equation u_xx + u_yy = 10 sin(8x(y-1)) on [-1,1]^2, u = 0
on the boundary.

NumPy version of p16.m (Chapter 7).

Tensor-product Chebyshev grid (N = 32) and Laplacian L = kron(I,D2) + kron(D2,I).
Grid functions are stretched to vectors column by column, like MATLAB's xx(:)
(order='F'), so y runs fastest.  For the plot, the solution is evaluated on a
finer grid through its 2-D polynomial interpolant.
"""
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import BarycentricInterpolator
from cheb_np import cheb

# Set up grids and tensor product Laplacian and solve for u:
N = 32
D, x = cheb(N)
y = x
xx, yy = np.meshgrid(x[1:N], y[1:N])
xx = xx.ravel(order='F')                      # stretch 2D grids to 1D vectors
yy = yy.ravel(order='F')
f = 10*np.sin(8*xx*(yy - 1))
D2 = D @ D
D2 = D2[1:N, 1:N]
I = np.eye(N - 1)
L = np.kron(I, D2) + np.kron(D2, I)           # Laplacian
t0 = time.perf_counter()
u = np.linalg.solve(L, f)                     # solve problem and watch the clock
print(f'Elapsed time is {time.perf_counter() - t0:.4f} seconds.')

# Reshape long 1D results onto 2D grid:
uu = np.zeros((N + 1, N + 1))
uu[1:N, 1:N] = u.reshape(N - 1, N - 1, order='F')
value = uu[N//4, N//4]                        # x = y = cos(pi/4) = 2^(-1/2)

# Interpolate to finer grid and plot:
xf = np.linspace(-1, 1, 51)                         # -1:0.04:1
P = BarycentricInterpolator(x, np.eye(N + 1))(xf)   # interpolation matrix
uuu = P @ uu @ P.T                                  # uuu[i, j] = p(xf[j], xf[i])
xxx, yyy = np.meshgrid(xf, xf)
fig = plt.figure(figsize=(9, 4.6), layout='constrained')
ax1 = fig.add_subplot(1, 2, 1)
ax1.spy(L, markersize=0.2, color='k')
ax1.set_title(f'L: {L.shape[0]} x {L.shape[1]}, {np.count_nonzero(L)} nonzeros')
ax2 = fig.add_subplot(1, 2, 2, projection='3d')
ax2.plot_surface(xxx, yyy, uuu, color='w', edgecolor='k', lw=0.3, shade=False)
ax2.view_init(30, -127.5)                           # MATLAB's default 3-D view
ax2.set(xlabel='$x$', ylabel='$y$', zlabel='$u$')
ax2.set_title(rf'$u(2^{{-1/2}}, 2^{{-1/2}})$ = {value:14.11f}')
plt.show()
