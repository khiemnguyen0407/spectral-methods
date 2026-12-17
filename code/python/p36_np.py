"""p36_np.py - Laplace equation on [-1,1]x[-1,1] with nonzero boundary conditions.

NumPy version of p36.m (Chapter 13).

u_xx + u_yy = 0 on the Chebyshev tensor grid (N = 24), boundary points included.
The rows of L = kron(I,D2) + kron(D2,I) belonging to boundary points are replaced
by rows of the identity, and the right-hand side holds the boundary values:
u = sin^4(pi x) on y = 1, x < 0; u = 0.2 sin(3 pi y) on x = 1; u = 0 elsewhere.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import RectBivariateSpline
from cheb_np import cheb

# Set up grid and 2D Laplacian, boundary points included:
N = 24; D, x = cheb(N); y = x
xx, yy = np.meshgrid(x, y); xx = xx.ravel(order='F'); yy = yy.ravel(order='F')
D2 = D @ D; I = np.eye(N + 1); L = np.kron(I, D2) + np.kron(D2, I)

# Impose boundary conditions by replacing appropriate rows of L:
b = np.nonzero((np.abs(xx) == 1) | (np.abs(yy) == 1))[0]   # boundary indices
L[b, :] = 0               # rows of the boundary nodes: u = rhs there, i.e.
L[b, b] = 1               # L(b,b) = eye(4N)
rhs = np.zeros((N + 1)**2)
bc1 = (yy == 1) & (xx < 0)
bc2 = xx == 1
rhs[bc1] = np.sin(np.pi*xx[bc1])**4
rhs[bc2] = 0.2*np.sin(3*np.pi*yy[bc2])

# Solve Laplace equation, reshape to 2D, and plot:
u = np.linalg.solve(L, rhs); uu = u.reshape(N + 1, N + 1, order='F')
xf = np.linspace(-1, 1, 51)                         # -1:.04:1
xxx, yyy = np.meshgrid(xf, xf)
# interp2(xx,yy,uu,xxx,yyy,'spline'): tensor-product not-a-knot cubic spline
# (RectBivariateSpline with s=0; it needs increasing x and y, hence the flips).
uuu = RectBivariateSpline(y[::-1], x[::-1], uu[::-1, ::-1], s=0)(xf, xf)
fig = plt.figure(figsize=(9, 6), layout='constrained')
ax = fig.add_subplot(projection='3d')
ax.plot_surface(xxx, yyy, uuu, rstride=1, cstride=1, color='w', edgecolor='k',
                lw=0.4, shade=False)
ax.set(xlim=(-1, 1), ylim=(-1, 1), zlim=(-.2, 1), xlabel='$x$', ylabel='$y$',
       zlabel='$u$')
ax.view_init(elev=45, azim=-20 - 90)              # MATLAB view(-20, 45)
ax.set_box_aspect(None, zoom=0.9)
ax.text(0, .8, .4, f'u(0,0) = {uu[N//2, N//2]:12.10f}', fontsize=12)
plt.show()
