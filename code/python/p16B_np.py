"""p16B_np.py - p16 with the Laplacian assembled block by block (no kron), N = 4.

NumPy version of p16B.m (Chapter 7).

The same Poisson problem as p16, u_xx + u_yy = 10 sin(8x(y-1)), u = 0 on the
boundary, on the 3 x 3 interior grid of the lecture's example.  With y running
fastest, D2 is added on the diagonal blocks My (fixed x: d^2/dy^2) and on the
strided index sets Mx (fixed y: d^2/dx^2); the result equals kron(I,D2) + kron(D2,I).
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import BarycentricInterpolator
from cheb_np import cheb

# Set up grids and assemble the tensor product Laplacian by hand:
N = 4                              # p16B.m has N = 3, which fails at uu(N/4+1, ...)
D, x = cheb(N)
y = x
xx, yy = np.meshgrid(x[1:N], y[1:N])
xx = xx.ravel(order='F')                      # stretch 2D grids to 1D vectors
yy = yy.ravel(order='F')
f = 10*np.sin(8*xx*(yy - 1))
D2 = D @ D
D2 = D2[1:N, 1:N]
L = np.zeros(((N - 1)**2, (N - 1)**2))
My = np.arange(N - 1)                         # 0, 1, ..., N-2
Mx = np.arange(0, (N - 1)*(N - 2) + 1, N - 1) # 0, N-1, ..., (N-1)(N-2)
for i in range(N - 1):
    index = My + i*(N - 1)                    # grid column i: x fixed, y varies
    L[np.ix_(index, index)] += D2
    index = Mx + i                            # grid row i: y fixed, x varies
    L[np.ix_(index, index)] += D2
I = np.eye(N - 1)
print('max|L - (kron(I,D2) + kron(D2,I))| =',
      np.abs(L - (np.kron(I, D2) + np.kron(D2, I))).max())
u = np.linalg.solve(L, f)                     # solve for u

# Reshape long 1D results onto 2D grid:
uu = np.zeros((N + 1, N + 1))
uu[1:N, 1:N] = u.reshape(N - 1, N - 1, order='F')
value = uu[N//4, N//4]                        # x = y = cos(pi/4) = 2^(-1/2)

# Interpolate to finer grid and plot:
xf = np.linspace(-1, 1, 51)                         # -1:0.04:1
P = BarycentricInterpolator(x, np.eye(N + 1))(xf)   # interpolation matrix
uuu = P @ uu @ P.T                                  # uuu[i, j] = p(xf[j], xf[i])
xxx, yyy = np.meshgrid(xf, xf)
fig = plt.figure(figsize=(9, 4), layout='constrained')
ax1 = fig.add_subplot(1, 2, 1)
ax1.spy(L, markersize=17, color='0.85')             # nonzero pattern of L ...
for (i, j), v in np.ndenumerate(L):                 # ... and its entries
    if v != 0:
        ax1.text(j, i, f'{v:.0f}', ha='center', va='center', fontsize=9)
ax1.set_title(f'L assembled block by block: {L.shape[0]} x {L.shape[1]}')
ax2 = fig.add_subplot(1, 2, 2, projection='3d')
ax2.set_box_aspect(None, zoom=0.85)
ax2.plot_surface(xxx, yyy, uuu, color='w', edgecolor='k', lw=0.3, shade=False)
ax2.view_init(30, -127.5)                           # MATLAB's default 3-D view
ax2.set(xlabel='$x$', ylabel='$y$', zlabel='$u$')
ax2.set_title(rf'$u(2^{{-1/2}}, 2^{{-1/2}})$ = {value:14.11f}')
plt.show()
