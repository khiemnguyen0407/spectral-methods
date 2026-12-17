"""ex103_torch.py - blow-up of u_t = u_xx + e^u: Chebyshev in x, RK4 in t.

PyTorch version of ex103.m (Chapter 10 exercises).

Exercise 10.3. The nonlinear heat equation u_t = u_xx + e^u on [-1, 1] with
u(+-1, t) = 0 and u(x, 0) = 0 has a solution that blows up in finite time
(at t = 3.5446...). Solve it with the Chebyshev second-derivative matrix D^2
(N = 64) and the classical 4th-order Runge-Kutta formula up to T = 3.5.
dt = 3.5e-6 is the RK4 stability limit 2.785/795730: the largest eigenvalue of
D^2 restricted to the interior points is about -7.96e5 (it grows like N^4).
"""
import sys
from pathlib import Path
import time
import torch
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
# The shared helpers (cheb, chebfft) live in code/python:
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'code' / 'python'))
from cheb_torch import cheb

torch.set_default_dtype(torch.float64)        # spectral accuracy needs float64
# 10^6 small steps (65 x 65 matrix): kernel-launch time dominates on the GPU,
# which is about 5 times slower than the CPU here.
device = torch.device('cpu')


def waterfall(ax, x, t, data):
    """MATLAB-style waterfall: one curve per row of data, each with a white
    'curtain' below it so that the curves in front hide those behind."""
    xs = torch.cat((x[:1], x, x[-1:])); zb = data.min().reshape(1)
    verts = [torch.stack((xs, torch.full_like(xs, tj), torch.cat((zb, uj, zb))), 1)
             for tj, uj in zip(t.tolist(), data)]
    ax.add_collection3d(Poly3DCollection(verts, facecolors='w', edgecolors='k',
                                         linewidths=0.4, clip_on=False))


N = 64
D, x = cheb(N, device=device)
D2 = D @ D
dt = 3.5e-6
v = torch.zeros(N + 1, device=device)   # initial condition

# Storage of the solution:
T = 3.5
nstep = round(T/dt)
nSlide = 500
tSlide = range(1, nstep + 2, round(nstep/nSlide))
nplots = len(tSlide)
t = torch.zeros(nplots, device=device)
u = torch.zeros(nplots, N + 1, device=device)
u[0] = v
j = 1


def f(w):
    """Right-hand side D2 w + e^w, set to zero at x = +-1 where u is fixed.
    Bug fix: ex103.m sets v(+-1) = 0 only after the full RK4 step, so its four
    stages use D2 without boundary conditions; the step is then unstable at
    this dt (spectral radius about 4) and v overflows to Inf in 13 steps."""
    r = D2 @ w + torch.exp(w)
    r[0] = 0
    r[N] = 0
    return r


tic = time.perf_counter()
with torch.inference_mode():            # no autograd bookkeeping: 25% faster
    for n in range(1, nstep + 1):
        a = f(v)
        b = f(v + dt/2*a)
        c = f(v + dt/2*b)
        d = f(v + dt*c)
        v = v + dt/6*(a + 2*b + 2*c + d)
        if n + 1 in tSlide:
            u[j] = v
            t[j] = n*dt
            j = j + 1
print(f'{nstep} time steps in {time.perf_counter() - tic:.0f} s; '
      f'max u(x, {T}) = {v.max().item():.6f}')

# Visualize the solution (every 5th of the 501 stored curves):
x, t, u = x.cpu(), t.cpu(), u.cpu()
fig = plt.figure(figsize=(9, 6), layout='constrained')
ax = fig.add_subplot(projection='3d')
waterfall(ax, x, t[::5], u[::5])
ax.view_init(elev=25, azim=-20 - 90)              # MATLAB view(-20, 25)
ax.set(xlim=(-1, 1), ylim=(0, T), zlim=(0, u.max().item()), xticks=[-1, 0, 1],
       xlabel='$x$', ylabel='$t$', zlabel='$u$')
ax.set_box_aspect((1, 1.4, 0.8), zoom=1.1)
ax.grid(False)
plt.show()
