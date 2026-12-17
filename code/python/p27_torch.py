"""p27_torch.py - KdV equation u_t + u u_x + u_xxx = 0 on [-pi, pi] by FFT.

PyTorch version of p27.m (Chapter 10).

In Fourier space u_hat_t = i k^3 u_hat - (i k/2) fft(u^2). The stiff linear
term is integrated exactly with the integrating factor exp(-i k^3 t), and the
nonlinear term by the classical 4th-order Runge-Kutta formula; v holds u_hat
and E = exp(i k^3 dt/2) carries it over half a time step. Initial data: two
solitons 3a^2 sech^2(a(x - x0)/2), a = 25 and 16, which collide and re-emerge.
"""
import math
import torch
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

torch.set_default_dtype(torch.float64)        # spectral accuracy needs float64
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
fft, ifft = torch.fft.fft, torch.fft.ifft


def waterfall(ax, x, t, data):
    """MATLAB-style waterfall: one curve per row of data, each with a white
    'curtain' below it so that the curves in front hide those behind."""
    xs = torch.cat((x[:1], x, x[-1:])); zb = data.min().reshape(1)
    verts = [torch.stack((xs, torch.full_like(xs, tj), torch.cat((zb, uj, zb))), 1)
             for tj, uj in zip(t.tolist(), data)]
    ax.add_collection3d(Poly3DCollection(verts, facecolors='w', edgecolors='k',
                                         linewidths=0.6, clip_on=False))


# Set up grid and two-soliton initial data:
N = 2**8
dt = 0.4/N**2
x = (2*math.pi/N)*torch.arange(-N//2, N//2, device=device)
A = 25
B = 16
u = 3*A**2/torch.cosh(.5*(A*(x + 2)))**2 + 3*B**2/torch.cosh(.5*(B*(x + 1)))**2
v = fft(u)
k = torch.cat((torch.arange(0, N//2), torch.tensor([0]),
               torch.arange(-N//2 + 1, 0))).to(device, torch.float64)
ik3 = 1j*k**3

# Solve PDE and plot results:
tmax = 0.006
nplots = math.floor((tmax/50)/dt)               # time steps between plots
nMax = round(tmax/dt)
udata = [u]
tdata = [0]
g = -.5j*dt*k
E = torch.exp(dt*ik3/2); E2 = E**2
for n in range(1, nMax + 1):
    t = n*dt
    a = g*fft(ifft(v).real**2)
    b = g*fft(ifft(E*(v + a/2)).real**2)        # 4th-order
    c = g*fft(ifft(E*v + b/2).real**2)          # Runge-Kutta
    d = g*fft(ifft(E2*v + E*c).real**2)
    v = E2*v + (E2*a + 2*E*(b + c) + d)/6
    if n % nplots == 0:
        u = ifft(v).real
        udata.append(u)
        tdata.append(t)
udata = torch.stack(udata).cpu(); tdata = torch.tensor(tdata)

fig = plt.figure(figsize=(9, 5.5), layout='constrained')
ax = fig.add_subplot(projection='3d')
waterfall(ax, x.cpu(), tdata, udata)
ax.view_init(elev=25, azim=-20 - 90)              # MATLAB view(-20, 25)
ax.set(xlim=(-math.pi, math.pi), ylim=(0, tmax), zlim=(0, 2000), zticks=[0, 2000],
       xlabel='$x$', ylabel='$t$')
ax.set_box_aspect((1, 1, .13), zoom=1.4)
ax.grid(False)
plt.show()
