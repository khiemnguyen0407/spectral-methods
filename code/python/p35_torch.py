"""p35_torch.py - Allen-Cahn equation as in p34, with boundary conditions imposed
explicitly ("method (II)").

PyTorch version of p35.m (Chapter 13).

u_t = eps u_xx + u - u^3, eps = 0.01, Chebyshev collocation (N = 64) and
forward Euler. After each time step the boundary values are overwritten:
u(1, t) = 1 + sin^2(t/5) (time dependent) and u(-1, t) = -1.
"""
import math
import torch
import matplotlib.pyplot as plt
from cheb_torch import cheb

torch.set_default_dtype(torch.float64)        # spectral accuracy needs float64
# 3.4 million sequential Euler steps on a vector of length 65: on a GPU the
# kernel-launch overhead dominates (about 4x slower than the CPU), so use the CPU.
device = torch.device('cpu')


def interp_matrix(x, xf):
    """Matrix P such that P @ v = p(xf), p the polynomial through (x_j, v_j) at
    the Chebyshev points x (barycentric formula: weights (-1)^j, halved at ends)."""
    w = (-1.0)**torch.arange(len(x), device=x.device); w[0] /= 2; w[-1] /= 2
    d = xf[:, None] - x[None, :]
    hit = d == 0                                     # xf coincides with a node
    P = w/torch.where(hit, 1.0, d)
    P = torch.where(hit.any(1, keepdim=True), hit.to(P.dtype), P)
    return P/P.sum(1, keepdim=True)


# Differentiation matrix and initial data:
N = 2**6
D, x = cheb(N, device=device)
D2 = D @ D
eps = 0.01                # parameter epsilon in the Allen-Cahn equation
if N <= 20:               # chosen time step
    dt = min(0.01, 50*N**-4/eps)
elif N > 20 and N <= 32:
    dt = min(0.01, 10*N**-4/eps)
else:
    dt = min(0.01, 5*N**-4/eps)
t = 0
v = .53*x + .47*torch.sin(-1.5*math.pi*x)

# Solve PDE by Euler formula and plot results:
tmax = 100
tplot = 2
nplots = round(tmax/tplot)
plotgap = round(tplot/dt)
dt = tplot/plotgap
xx = torch.linspace(-1, 1, 101, device=device)
# p35.m uses polyval(polyfit(x,v,N),xx); for N = 64 the monomial fit is badly
# conditioned, so the same polynomial is evaluated by the barycentric formula.
P = interp_matrix(x, xx)
vv = P @ v
plotdata = [vv]
tdata = [t]
for i in range(nplots):
    for n in range(plotgap):
        t = t + dt
        v = v + dt*(eps*D2 @ v + v - v**3)          # forward Euler
        v[0] = 1 + math.sin(t/5)**2                 # BC at the rightmost point
        v[-1] = -1                                  # BC at the leftmost point
    vv = P @ v                                      # store at desired times
    plotdata.append(vv)
    tdata.append(t)
plotdata = torch.stack(plotdata).cpu(); tdata = torch.tensor(tdata)

fig = plt.figure(figsize=(9, 6), layout='constrained')
ax = fig.add_subplot(projection='3d')
X, Tt = torch.meshgrid(xx.cpu(), tdata, indexing='xy')
ax.plot_surface(X, Tt, plotdata, rstride=1, cstride=1, color='w', edgecolor='k',
                lw=0.3, shade=False)
ax.view_init(elev=55, azim=-60 - 90)              # MATLAB view(-60, 55)
ax.set(xlim=(-1, 1), ylim=(0, tmax), zlim=(-1, 2), xlabel='$x$', ylabel='$t$',
       zlabel='$u$')
plt.show()
