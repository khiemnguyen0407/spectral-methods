"""p17_np.py - Helmholtz equation u_xx + u_yy + k^2 u = f on [-1,1]^2, u = 0 on
the boundary (compare p16).

NumPy version of p17.m (Chapter 7).

Tensor-product Chebyshev grid (N = 24), operator L = kron(I,D2) + kron(D2,I)
+ k^2 I with k = 9, and f = exp(-10((y-1)^2 + (x-1/2)^2)).  Grid functions are
stretched to vectors as by MATLAB's xx(:) (order='F').  For the plots, the
solution is evaluated on a finer grid through its 2-D polynomial interpolant.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import BarycentricInterpolator
from cheb_np import cheb

# Set up spectral grid and tensor product Helmholtz operator:
N = 24
D, x = cheb(N)
y = x
xx, yy = np.meshgrid(x[1:N], y[1:N])
xx = xx.ravel(order='F')                      # stretch 2D grids to 1D vectors
yy = yy.ravel(order='F')
f = np.exp(-10*((yy - 1)**2 + (xx - 0.5)**2))
D2 = D @ D
D2 = D2[1:N, 1:N]
I = np.eye(N - 1)
k = 9
L = np.kron(I, D2) + np.kron(D2, I) + k**2*np.eye((N - 1)**2)

# Solve for u, reshape to 2D grid, and plot:
u = np.linalg.solve(L, f)
uu = np.zeros((N + 1, N + 1))
uu[1:N, 1:N] = u.reshape(N - 1, N - 1, order='F')
value = uu[N//2, N//2]                              # u(0, 0)
xf = np.linspace(-1, 1, 61)                         # -1:1/30:1
P = BarycentricInterpolator(x, np.eye(N + 1))(xf)   # interpolation matrix
uuu = P @ uu @ P.T                                  # uuu[i, j] = p(xf[j], xf[i])
xxx, yyy = np.meshgrid(xf, xf)
fig = plt.figure(figsize=(9, 4.4), layout='constrained')
ax1 = fig.add_subplot(1, 2, 1, projection='3d')
ax1.set_box_aspect(None, zoom=0.9)
ax1.plot_surface(xxx, yyy, uuu, color='w', edgecolor='k', lw=0.3, shade=False)
ax1.view_init(30, -127.5)                           # MATLAB's default 3-D view
ax1.set(xlabel='$x$', ylabel='$y$', zlabel='$u$', title=f'u(0,0) = {value:13.11f}')
ax2 = fig.add_subplot(1, 2, 2)
cs = ax2.contour(xxx, yyy, uuu, colors='k', linewidths=0.8)
ax2.clabel(cs, fontsize=8)
ax2.set(xlabel='$x$', ylabel='$y$', aspect='equal', title='contours of $u$')
plt.show()
