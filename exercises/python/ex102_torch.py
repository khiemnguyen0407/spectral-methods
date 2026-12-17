"""ex102_torch.py - u_t = u_x by Chebyshev collocation and Adams-Bashforth 3.

PyTorch version of ex102.m (Chapter 10 exercises).

Exercise 10.2. Solve the first-order wave equation u_t = u_x on [-1, 1] with
the inflow condition u(1, t) = 0 and initial data
u(x, 0) = exp(-60 (x - 1/2)^2), using the Chebyshev differentiation matrix D
(N = 128) in x and the third-order Adams-Bashforth formula in t:
    v^{n+1} = v^n + (dt/12) D (23 v^n - 16 v^{n-1} + 5 v^{n-2}).
The exact solution u = exp(-60 (x + t - 1/2)^2) supplies the starting values at
t = -dt, -2 dt. The pulse moves to the left and leaves through x = -1.
"""
import sys
from pathlib import Path
import torch
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
# The shared helpers (cheb, chebfft) live in code/python:
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'code' / 'python'))
from cheb_torch import cheb

torch.set_default_dtype(torch.float64)        # spectral accuracy needs float64
# 38400 steps with a 129 x 129 matrix: the kernel-launch time dominates on the
# GPU, which is about twice as slow as the CPU here.
device = torch.device('cpu')


def waterfall(ax, x, t, data):
    """MATLAB-style waterfall: one curve per row of data, each with a white
    'curtain' below it so that the curves in front hide those behind."""
    xs = torch.cat((x[:1], x, x[-1:])); zb = data.min().reshape(1)
    verts = [torch.stack((xs, torch.full_like(xs, tj), torch.cat((zb, uj, zb))), 1)
             for tj, uj in zip(t.tolist(), data)]
    ax.add_collection3d(Poly3DCollection(verts, facecolors='w', edgecolors='k',
                                         linewidths=0.6, clip_on=False))


N = 128
dt = 0.01/N
beta = 0.5
D, x = cheb(N, device=device)
# Initial condition and exact solution u(x, t) = exp(-60*(x + t - 0.5)^2) at
# t = -dt, -2*dt. Bug fix: ex102.m uses x + dt and x + 2*dt (the values at
# t = +dt, +2*dt), which belong to u_t + u_x = 0, not to the scheme below.
v = torch.exp(-60*(x - beta)**2)
vOld = torch.exp(-60*(x - dt - beta)**2)
vOldOld = torch.exp(-60*(x - 2*dt - beta)**2)
v[0] = vOld[0] = vOldOld[0] = 0   # u(1, t) = 0 (ex102.m: reset in the loop)

T = 3
nstep = round(T/dt)
nSlide = 50
tSlide = range(1, nstep + 2, round(nstep/nSlide))
nplots = len(tSlide)
t = torch.zeros(nplots, device=device)
u = torch.zeros(nplots, N + 1, device=device)
u[0] = v
j = 1
for n in range(1, nstep + 1):
    vNew = v + (dt/12)*(D @ (23*v - 16*vOld + 5*vOldOld))
    vNew[0] = 0
    vOldOld = vOld
    vOld = v
    v = vNew
    if n + 1 in tSlide:
        u[j] = v
        t[j] = n*dt
        j = j + 1
err = (u - torch.exp(-60*(x + t[:, None] - beta)**2)).abs().max()
print(f'max error at the {nplots} plotted times: {err:.2e}')

# Plot results:
x, t, u = x.cpu(), t.cpu(), u.cpu()
fig = plt.figure(figsize=(9, 6), layout='constrained')
ax = fig.add_subplot(projection='3d')
waterfall(ax, x, t, u)
ax.view_init(elev=40, azim=-60)       # ex102.m: view(10, 70), too flat here
ax.set(xlim=(-1, 1), ylim=(0, T), zlim=(-0.1, 2), xticks=[-1, 0, 1],
       zticks=[0, 1, 2], xlabel='$x$', ylabel='$t$', zlabel='$u$')
ax.set_box_aspect((1.3, 1.6, 0.7), zoom=0.95)
ax.grid(False)
plt.show()
