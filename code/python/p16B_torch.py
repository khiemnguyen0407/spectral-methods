"""p16B_torch.py - p16 with the Laplacian assembled block by block (no kron), N = 4.

PyTorch version of p16B.m (Chapter 7).

The same Poisson problem as p16, u_xx + u_yy = 10 sin(8x(y-1)), u = 0 on the
boundary, on the 3 x 3 interior grid of the lecture's example.  With y running
fastest, D2 is added on the diagonal blocks My (fixed x: d^2/dy^2) and on the
strided index sets Mx (fixed y: d^2/dx^2); the result equals kron(I,D2) + kron(D2,I).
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


# Set up grids and assemble the tensor product Laplacian by hand:
N = 4                              # p16B.m has N = 3, which fails at uu(N/4+1, ...)
D, x = cheb(N, device=device)
y = x
xx, yy = torch.meshgrid(x[1:N], y[1:N], indexing='xy')
xx = xx.T.flatten()                           # stretch 2D grids to 1D vectors
yy = yy.T.flatten()                           # (column by column, as xx(:))
f = 10*torch.sin(8*xx*(yy - 1))
D2 = D @ D
D2 = D2[1:N, 1:N]
L = torch.zeros((N - 1)**2, (N - 1)**2, device=device)
My = torch.arange(N - 1, device=device)                         # 0, 1, ..., N-2
Mx = torch.arange(0, (N - 1)*(N - 2) + 1, N - 1, device=device) # 0, N-1, ...
for i in range(N - 1):
    index = My + i*(N - 1)                    # grid column i: x fixed, y varies
    L[index[:, None], index] += D2
    index = Mx + i                            # grid row i: y fixed, x varies
    L[index[:, None], index] += D2
I = torch.eye(N - 1, device=device)
print('max|L - (kron(I,D2) + kron(D2,I))| =',
      (L - (torch.kron(I, D2) + torch.kron(D2, I))).abs().max().item())
u = torch.linalg.solve(L, f)                  # solve for u

# Reshape long 1D results onto 2D grid:
uu = torch.zeros(N + 1, N + 1, device=device)
uu[1:N, 1:N] = u.reshape(N - 1, N - 1).T
value = uu[N//4, N//4].item()                 # x = y = cos(pi/4) = 2^(-1/2)

# Interpolate to finer grid and plot:
xf = torch.linspace(-1, 1, 51, device=device)       # -1:0.04:1
P = interp_matrix(x, xf)                            # interpolation matrix
uuu = P @ uu @ P.T                                  # uuu[i, j] = p(xf[j], xf[i])
xxx, yyy = torch.meshgrid(xf.cpu(), xf.cpu(), indexing='xy')
fig = plt.figure(figsize=(9, 4), layout='constrained')
ax1 = fig.add_subplot(1, 2, 1)
ax1.spy(L.cpu(), markersize=17, color='0.85')       # nonzero pattern of L ...
for i, j in L.nonzero().tolist():                   # ... and its entries
    ax1.text(j, i, f'{L[i, j]:.0f}', ha='center', va='center', fontsize=9)
ax1.set_title(f'L assembled block by block: {L.shape[0]} x {L.shape[1]}')
ax2 = fig.add_subplot(1, 2, 2, projection='3d')
ax2.set_box_aspect(None, zoom=0.85)
ax2.plot_surface(xxx, yyy, uuu.cpu(), color='w', edgecolor='k', lw=0.3, shade=False)
ax2.view_init(30, -127.5)                           # MATLAB's default 3-D view
ax2.set(xlabel='$x$', ylabel='$y$', zlabel='$u$')
ax2.set_title(rf'$u(2^{{-1/2}}, 2^{{-1/2}})$ = {value:14.11f}')
plt.show()
