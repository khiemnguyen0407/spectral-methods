"""p16_torch.py - Poisson equation u_xx + u_yy = 10 sin(8x(y-1)) on [-1,1]^2, u = 0
on the boundary.

PyTorch version of p16.m (Chapter 7).

Tensor-product Chebyshev grid (N = 32) and Laplacian L = kron(I,D2) + kron(D2,I).
Grid functions are stretched to vectors column by column, like MATLAB's xx(:)
(transpose, then flatten), so y runs fastest.  For the plot, the solution is
evaluated on a finer grid through its 2-D polynomial interpolant.
"""
import time
import torch
import matplotlib.pyplot as plt
from cheb_torch import cheb

torch.set_default_dtype(torch.float64)        # spectral accuracy needs float64
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def interp_matrix(x, xf):
    """Matrix P such that P @ u = p(xf), p the polynomial through (x_j, u_j) at
    the Chebyshev points x (barycentric formula: weights (-1)^j, halved at ends)."""
    w = (-1.0)**torch.arange(len(x), device=x.device); w[0] /= 2; w[-1] /= 2
    d = xf[:, None] - x[None, :]
    hit = d == 0                                     # xf coincides with a node
    P = w/torch.where(hit, 1.0, d)
    P = torch.where(hit.any(1, keepdim=True), hit.to(P.dtype), P)
    return P/P.sum(1, keepdim=True)


# Set up grids and tensor product Laplacian and solve for u:
N = 32
D, x = cheb(N, device=device)
y = x
xx, yy = torch.meshgrid(x[1:N], y[1:N], indexing='xy')
xx = xx.T.flatten()                           # stretch 2D grids to 1D vectors
yy = yy.T.flatten()                           # (column by column, as xx(:))
f = 10*torch.sin(8*xx*(yy - 1))
D2 = D @ D
D2 = D2[1:N, 1:N]
I = torch.eye(N - 1, device=device)
L = torch.kron(I, D2) + torch.kron(D2, I)     # Laplacian
t0 = time.perf_counter()
u = torch.linalg.solve(L, f)                  # solve problem and watch the clock
if device.type == 'cuda':
    torch.cuda.synchronize()
print(f'Elapsed time is {time.perf_counter() - t0:.4f} seconds.')

# Reshape long 1D results onto 2D grid:
uu = torch.zeros(N + 1, N + 1, device=device)
uu[1:N, 1:N] = u.reshape(N - 1, N - 1).T
value = uu[N//4, N//4].item()                 # x = y = cos(pi/4) = 2^(-1/2)

# Interpolate to finer grid and plot:
xf = torch.linspace(-1, 1, 51, device=device)       # -1:0.04:1
P = interp_matrix(x, xf)                            # interpolation matrix
uuu = P @ uu @ P.T                                  # uuu[i, j] = p(xf[j], xf[i])
xxx, yyy = torch.meshgrid(xf.cpu(), xf.cpu(), indexing='xy')
fig = plt.figure(figsize=(9, 4.6), layout='constrained')
ax1 = fig.add_subplot(1, 2, 1)
ax1.spy(L.cpu(), markersize=0.2, color='k')
ax1.set_title(f'L: {L.shape[0]} x {L.shape[1]}, {torch.count_nonzero(L)} nonzeros')
ax2 = fig.add_subplot(1, 2, 2, projection='3d')
ax2.plot_surface(xxx, yyy, uuu.cpu(), color='w', edgecolor='k', lw=0.3, shade=False)
ax2.view_init(30, -127.5)                           # MATLAB's default 3-D view
ax2.set(xlabel='$x$', ylabel='$y$', zlabel='$u$')
ax2.set_title(rf'$u(2^{{-1/2}}, 2^{{-1/2}})$ = {value:14.11f}')
plt.show()
