"""ex104_np.py - Burgers equation u_t + (u^2)_x = eps u_xx on [-pi, pi].

NumPy version of ex104.m (Chapter 10 exercises).

Exercise 10.4. Solve the viscous Burgers equation u_t + (u^2)_x = eps u_xx,
eps = 0.01, with periodic boundary conditions on [-pi, pi] and initial data
u(x, 0) = sin^2(x) for x <= 0, 0 for x > 0 (N = 256, dt = 0.001, T = 3).
As in Program 27, u_hat_t = -eps k^2 u_hat - i k fft(u^2): the diffusion term
is integrated exactly with the integrating factor exp(eps k^2 t), the
nonlinear term by the classical 4th-order Runge-Kutta formula; E carries
u_hat over half a time step. The humps steepen into viscous shocks.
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


L = np.pi
N = 2**8
scale = L/np.pi           # scale factor transforming [-pi, pi] --> [-L, L]
x = scale*(2*np.pi/N)*np.arange(-N//2, N//2)
dt = 0.001
T = 3
nStep = round(T/dt)
nSlide = 50
tSlide = range(1, nStep + 2, round(nStep/nSlide))
nplot = len(tSlide)
t = np.zeros(nplot)
# Initial condition:
iu = np.zeros(N)
iu[x <= 0] = np.sin(x[x <= 0])**2
iu[x > 0] = 0

# Solution, one row per stored time:
u = np.zeros((nplot, N))
u[0] = iu
# Wave numbers, scaled to [-L, L] (ex104.m omits /scale, harmless as L = pi):
ko = np.concatenate((np.arange(0, N//2), [0], np.arange(-N//2 + 1, 0)))/scale
ke = np.concatenate((np.arange(0, N//2 + 1), np.arange(-N//2 + 1, 0)))/scale
epsilon = 0.01
E = np.exp(-0.5*epsilon*dt*ke**2)
E2 = E**2
g = -1j*ko*dt

# 4th-order Runge-Kutta method for the equation discretized in space:
uhat = np.fft.fft(u[0])
j = 1
for n in range(1, nStep + 1):
    b1 = np.real(np.fft.ifft(uhat))
    a1 = g*np.fft.fft(b1**2)
    b2 = np.real(np.fft.ifft(E*(uhat + 0.5*a1)))
    a2 = g*np.fft.fft(b2**2)
    b3 = np.real(np.fft.ifft(E*uhat + 0.5*a2))
    a3 = g*np.fft.fft(b3**2)
    b4 = np.real(np.fft.ifft(E2*uhat + E*a3))
    a4 = g*np.fft.fft(b4**2)
    # Update solution in Fourier space at next time step.
    uhat = E2*uhat + (E2*a1 + 2*E*(a2 + a3) + a4)/6
    if np.isnan(uhat).any():
        raise SystemExit(f'The solution is unstable up to time T = {n*dt:g}')
    if n + 1 in tSlide:
        u[j] = np.real(np.fft.ifft(uhat))
        t[j] = n*dt
        j = j + 1
if j == nplot:            # all snapshots stored
    print(f'The solution is stable up to this step T = {t[-1]:g}.')

# Plot the solution in time:
fig = plt.figure(figsize=(9, 6), layout='constrained')
ax = fig.add_subplot(projection='3d')
waterfall(ax, x, t, u)
ax.view_init(elev=30, azim=-37.5 - 90)            # MATLAB default 3-D view
ax.set(xlim=(-L, L), ylim=(0, T), zlim=(u.min(), u.max()), xlabel='$x$',
       ylabel='$t$', zlabel='$u$')
ax.set_box_aspect((1.4, 1.4, 0.6), zoom=1.0)
ax.grid(False)
plt.show()
