"""ex133_torch.py - wave equation u_tt = u_xx with Dirichlet and Neumann BCs.

PyTorch version of ex133.m (Chapter 13 exercises).

Exercise 13.3. Solve the second-order wave equation u_tt = u_xx on [-1, 1]
with the time-dependent Dirichlet condition u(1, t) = sin(10t) and the Neumann
condition u_x(-1, t) = 0, starting from the left-moving pulse
u(x, t) = exp(-200 (x + t)^2) at t = 0 and t = -dt. Chebyshev collocation
(N = 256) in x and the leap-frog formula in t,
    v^{n+1} = 2 v^n - v^{n-1} + dt^2 D^2 v^n,
then v_0 = sin(10 t) and v_N from row N of D: (D v)_N = 0 gives
    v_N = -(D_{N,0} v_0 + ... + D_{N,N-1} v_{N-1}) / D_{N,N}.
The pulse is reflected at x = -1 without change of sign, while the boundary
x = 1 sends waves of frequency 10 into the domain.
"""
import sys
from pathlib import Path
import math
import torch
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
# The shared helpers (cheb, chebfft) live in code/python:
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'code' / 'python'))
from cheb_torch import cheb

torch.set_default_dtype(torch.float64)        # spectral accuracy needs float64
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def waterfall(ax, x, t, data):
    """MATLAB-style waterfall: one curve per row of data, each with a white
    'curtain' below it so that the curves in front hide those behind."""
    xs = torch.cat((x[:1], x, x[-1:])); zb = data.min().reshape(1)
    verts = [torch.stack((xs, torch.full_like(xs, tj), torch.cat((zb, uj, zb))), 1)
             for tj, uj in zip(t.tolist(), data)]
    ax.add_collection3d(Poly3DCollection(verts, facecolors='w', edgecolors='k',
                                         linewidths=0.6, clip_on=False))


N = 2**8
D, x = cheb(N, device=device)
D2 = D @ D
BC = -D[N, :N]/D[N, N]    # v_N = BC @ v[:N] makes (D v)_N = 0

T = 1.0
dt = 4/N**2
nstep = round(T/dt)
dt = T/nstep
nSlide = 50
tSlide = range(1, nstep + 2, round(nstep/nSlide))
nplots = len(tSlide)
t = torch.zeros(nplots)

# Initial conditions:
v = torch.exp(-200*x**2)
vold = torch.exp(-200*(x - dt)**2)

u = torch.zeros(nplots, N + 1, device=device)
u[0] = v
j = 1
for n in range(1, nstep + 1):
    vnew = 2*v - vold + dt**2*(D2 @ v)
    vold = v
    v = vnew
    v[0] = math.sin(10*n*dt)        # Dirichlet BC at x = 1
    v[N] = BC @ v[:N]               # Neumann BC at x = -1
    if n + 1 in tSlide:
        u[j] = v
        t[j] = n*dt
        j = j + 1

# Plot the wave solution:
x, u = x.cpu(), u.cpu()
fig = plt.figure(figsize=(9, 6), layout='constrained')
ax = fig.add_subplot(projection='3d')
waterfall(ax, x, t, u)
ax.view_init(elev=40, azim=-60)       # ex133.m: view(10, 70), too flat here
ax.set(xlim=(-1, 1), ylim=(0, T), zlim=(-2, 2), xticks=[-1, 0, 1],
       zticks=[-2, 0, 2], xlabel='$x$', ylabel='$t$', zlabel='$u$')
ax.set_box_aspect((1.3, 1.6, 0.7), zoom=0.95)
ax.grid(False)
plt.show()
