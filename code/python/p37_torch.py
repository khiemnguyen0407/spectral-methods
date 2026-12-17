"""p37_torch.py - 2D "wave tank" with Neumann BCs for |y| = 1.

PyTorch version of p37.m (Chapter 13).

Wave equation u_tt = u_xx + u_yy on [-A, A] x [-1, 1], A = 3: periodic Fourier
grid in x (Nx = 50), Chebyshev grid in y (Ny = 30), leap frog in time. The
Neumann conditions u_y(x, +-1) = 0, i.e. rows 0 and Ny of Dy @ u equal to zero,
give the boundary values from the interior ones: u[[0, Ny], :] = BC @ u[1:Ny, :]
with BC = -Dy[b, b]^(-1) Dy[b, 1:Ny], b = [0, Ny]. A Gaussian pulse starts to
the right at x = -1.5; we show it at t = 0, 2, 4.
"""
import math
import torch
import matplotlib.pyplot as plt
from cheb_torch import cheb

torch.set_default_dtype(torch.float64)        # spectral accuracy needs float64
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def toeplitz(c):
    """Symmetric Toeplitz matrix with first column c: T[i, j] = c[|i - j|]."""
    i = torch.arange(len(c), device=c.device)
    return c[(i[:, None] - i[None, :]).abs()]


# x variable in [-A, A], Fourier:
A = 3
Nx = 50
dx = 2*A/Nx
x = -A + dx*torch.arange(1, Nx + 1, device=device)
k = torch.arange(1, Nx, device=device)
D2x = (math.pi/A)**2*toeplitz(torch.cat((
    torch.tensor([-1/(3*(dx/A)**2) - 1/6], device=device),
    .5*(-1.0)**(k + 1)/torch.sin((math.pi*dx/A)*k/2)**2)))

# y variable in [-1, 1], Chebyshev:
Ny = 30
Dy, y = cheb(Ny, device=device); D2y = Dy @ Dy
b = [0, Ny]
BC = -torch.linalg.solve(Dy[b][:, b], Dy[b, 1:Ny])

# Time-stepping by leap frog formula:
dt = 5/(Nx + Ny**2)
plotgap = round(2/dt); dt = 2/plotgap

# Grid and initial data:
xx, yy = torch.meshgrid(x, y, indexing='xy')
vv = torch.exp(-8*((xx + 1.5)**2 + yy**2))
vvold = torch.exp(-8*((xx + dt + 1.5)**2 + yy**2))

# Loop for computing the solution in time:
fig, axs = plt.subplots(3, 1, figsize=(9, 6.5), layout='constrained',
                        subplot_kw=dict(projection='3d'))
vvdata = []
for n in range(2*plotgap + 1):
    t = n*dt
    if (n + .5) % plotgap < 1:                      # t = 0, 2, 4
        vvdata.append(vv)
        ax = axs[n//plotgap]
        ax.plot_surface(xx.cpu(), yy.cpu(), vv.cpu(), rstride=1, cstride=1, color='w',
                        edgecolor='k', lw=0.3, shade=False, clip_on=False)
        ax.view_init(elev=60, azim=-10 - 90)        # MATLAB view(-10, 60)
        ax.set(xlim=(-A, A), ylim=(-1, 1), zlim=(-0.15, 1), zticks=[],
               xticks=[-2, 0, 2], yticks=[-1, 0, 1])
        ax.tick_params(labelsize=8, pad=0)
        ax.set_box_aspect((3, 1, 0.5), zoom=1.7)
        ax.text(-2.5, 1, .5, f't = {t:g}', fontsize=14)
        ax.grid(False)
    vvnew = 2*vv - vvold + dt**2*(vv @ D2x + D2y @ vv)
    vvold = vv; vv = vvnew
    vv[[0, Ny], :] = BC @ vv[1:Ny, :]               # Neumann BCs for |y| = 1
vvdata = torch.stack(vvdata).cpu()
plt.show()
