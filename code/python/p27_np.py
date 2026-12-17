"""p27_np.py - KdV equation u_t + u u_x + u_xxx = 0 on [-pi, pi] by FFT.

NumPy version of p27.m (Chapter 10).

In Fourier space u_hat_t = i k^3 u_hat - (i k/2) fft(u^2). The stiff linear
term is integrated exactly with the integrating factor exp(-i k^3 t), and the
nonlinear term by the classical 4th-order Runge-Kutta formula; v holds u_hat
and E = exp(i k^3 dt/2) carries it over half a time step. Initial data: two
solitons 3a^2 sech^2(a(x - x0)/2), a = 25 and 16, which collide and re-emerge.
"""
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def waterfall(ax, x, t, data):
    """MATLAB-style waterfall: one curve per row of data, each with a white
    'curtain' below it so that the curves in front hide those behind."""
    xs = np.concatenate(([x[0]], x, [x[-1]])); zb = data.min()
    verts = [np.column_stack((xs, np.full_like(xs, tj), np.r_[zb, uj, zb]))
             for tj, uj in zip(t, data)]
    ax.add_collection3d(Poly3DCollection(verts, facecolors='w', edgecolors='k',
                                         linewidths=0.6, clip_on=False))


# Set up grid and two-soliton initial data:
N = 2**8
dt = 0.4/N**2
x = (2*np.pi/N)*np.arange(-N//2, N//2)
A = 25
B = 16
u = 3*A**2/np.cosh(.5*(A*(x + 2)))**2 + 3*B**2/np.cosh(.5*(B*(x + 1)))**2
v = np.fft.fft(u)
k = np.concatenate((np.arange(0, N//2), [0], np.arange(-N//2 + 1, 0)))
ik3 = 1j*k**3

# Solve PDE and plot results:
tmax = 0.006
nplots = int(np.floor((tmax/50)/dt))            # time steps between plots
nMax = round(tmax/dt)
udata = [u]
tdata = [0]
g = -.5j*dt*k
E = np.exp(dt*ik3/2); E2 = E**2
for n in range(1, nMax + 1):
    t = n*dt
    a = g*np.fft.fft(np.real(np.fft.ifft(v))**2)
    b = g*np.fft.fft(np.real(np.fft.ifft(E*(v + a/2)))**2)   # 4th-order
    c = g*np.fft.fft(np.real(np.fft.ifft(E*v + b/2))**2)     # Runge-Kutta
    d = g*np.fft.fft(np.real(np.fft.ifft(E2*v + E*c))**2)
    v = E2*v + (E2*a + 2*E*(b + c) + d)/6
    if n % nplots == 0:
        u = np.real(np.fft.ifft(v))
        udata.append(u)
        tdata.append(t)
udata = np.array(udata); tdata = np.array(tdata)

fig = plt.figure(figsize=(9, 5.5), layout='constrained')
ax = fig.add_subplot(projection='3d')
waterfall(ax, x, tdata, udata)
ax.view_init(elev=25, azim=-20 - 90)              # MATLAB view(-20, 25)
ax.set(xlim=(-np.pi, np.pi), ylim=(0, tmax), zlim=(0, 2000), zticks=[0, 2000],
       xlabel='$x$', ylabel='$t$')
ax.set_box_aspect((1, 1, .13), zoom=1.4)
ax.grid(False)
plt.show()
