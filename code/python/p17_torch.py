"""p17_torch.py - Helmholtz equation u_xx + u_yy + k^2 u = f on [-1,1]^2, u = 0 on
the boundary (compare p16).

PyTorch version of p17.m (Chapter 7).

Tensor-product Chebyshev grid (N = 24), operator L = kron(I,D2) + kron(D2,I)
+ k^2 I with k = 9, and f = exp(-10((y-1)^2 + (x-1/2)^2)).  Grid functions are
stretched to vectors as by MATLAB's xx(:) (transpose, then flatten).  For the
plots, the solution is evaluated on a finer grid through its 2-D polynomial
interpolant.
"""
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


# Set up spectral grid and tensor product Helmholtz operator:
N = 24
D, x = cheb(N, device=device)
y = x
xx, yy = torch.meshgrid(x[1:N], y[1:N], indexing='xy')
xx = xx.T.flatten()                           # stretch 2D grids to 1D vectors
yy = yy.T.flatten()                           # (column by column, as xx(:))
f = torch.exp(-10*((yy - 1)**2 + (xx - 0.5)**2))
D2 = D @ D
D2 = D2[1:N, 1:N]
I = torch.eye(N - 1, device=device)
k = 9
L = torch.kron(I, D2) + torch.kron(D2, I) + k**2*torch.eye((N - 1)**2, device=device)

# Solve for u, reshape to 2D grid, and plot:
u = torch.linalg.solve(L, f)
uu = torch.zeros(N + 1, N + 1, device=device)
uu[1:N, 1:N] = u.reshape(N - 1, N - 1).T
value = uu[N//2, N//2].item()                       # u(0, 0)
xf = torch.linspace(-1, 1, 61, device=device)       # -1:1/30:1
P = interp_matrix(x, xf)                            # interpolation matrix
uuu = P @ uu @ P.T                                  # uuu[i, j] = p(xf[j], xf[i])
xxx, yyy = torch.meshgrid(xf.cpu(), xf.cpu(), indexing='xy')
fig = plt.figure(figsize=(9, 4.4), layout='constrained')
ax1 = fig.add_subplot(1, 2, 1, projection='3d')
ax1.set_box_aspect(None, zoom=0.9)
ax1.plot_surface(xxx, yyy, uuu.cpu(), color='w', edgecolor='k', lw=0.3, shade=False)
ax1.view_init(30, -127.5)                           # MATLAB's default 3-D view
ax1.set(xlabel='$x$', ylabel='$y$', zlabel='$u$', title=f'u(0,0) = {value:13.11f}')
ax2 = fig.add_subplot(1, 2, 2)
cs = ax2.contour(xxx, yyy, uuu.cpu(), colors='k', linewidths=0.8)
ax2.clabel(cs, fontsize=8)
ax2.set(xlabel='$x$', ylabel='$y$', aspect='equal', title='contours of $u$')
plt.show()
