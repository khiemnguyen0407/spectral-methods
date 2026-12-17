"""p36_torch.py - Laplace equation on [-1,1]x[-1,1] with nonzero boundary conditions.

PyTorch version of p36.m (Chapter 13).

u_xx + u_yy = 0 on the Chebyshev tensor grid (N = 24), boundary points included.
The rows of L = kron(I,D2) + kron(D2,I) belonging to boundary points are replaced
by rows of the identity, and the right-hand side holds the boundary values:
u = sin^4(pi x) on y = 1, x < 0; u = 0.2 sin(3 pi y) on x = 1; u = 0 elsewhere.
"""
import math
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


# Set up grid and 2D Laplacian, boundary points included:
N = 24; D, x = cheb(N, device=device); y = x
xx, yy = torch.meshgrid(x, y, indexing='xy')
xx = xx.T.flatten(); yy = yy.T.flatten()          # column by column, as xx(:)
D2 = D @ D; I = torch.eye(N + 1, device=device)
L = torch.kron(I, D2) + torch.kron(D2, I)

# Impose boundary conditions by replacing appropriate rows of L:
b = torch.nonzero((xx.abs() == 1) | (yy.abs() == 1)).flatten()   # boundary indices
L[b, :] = 0               # rows of the boundary nodes: u = rhs there, i.e.
L[b, b] = 1               # L(b,b) = eye(4N)
rhs = torch.zeros((N + 1)**2, device=device)
bc1 = (yy == 1) & (xx < 0)
bc2 = xx == 1
rhs[bc1] = torch.sin(math.pi*xx[bc1])**4
rhs[bc2] = 0.2*torch.sin(3*math.pi*yy[bc2])

# Solve Laplace equation, reshape to 2D, and plot:
u = torch.linalg.solve(L, rhs); uu = u.reshape(N + 1, N + 1).T
xf = torch.linspace(-1, 1, 51, device=device)      # -1:.04:1
xxx, yyy = torch.meshgrid(xf.cpu(), xf.cpu(), indexing='xy')
# Instead of interp2(...,'spline'): the 2-D polynomial interpolant of uu (same
# degree N in x and y), evaluated by the barycentric formula in each direction.
P = interp_matrix(x, xf)
uuu = P @ uu @ P.T                                  # uuu[i, j] = p(xf[j], xf[i])
fig = plt.figure(figsize=(9, 6), layout='constrained')
ax = fig.add_subplot(projection='3d')
ax.plot_surface(xxx, yyy, uuu.cpu(), rstride=1, cstride=1, color='w', edgecolor='k',
                lw=0.4, shade=False)
ax.set(xlim=(-1, 1), ylim=(-1, 1), zlim=(-.2, 1), xlabel='$x$', ylabel='$y$',
       zlabel='$u$')
ax.view_init(elev=45, azim=-20 - 90)              # MATLAB view(-20, 45)
ax.set_box_aspect(None, zoom=0.9)
ax.text(0, .8, .4, f'u(0,0) = {uu[N//2, N//2]:12.10f}', fontsize=12)
plt.show()
