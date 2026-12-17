"""ex105_np.py - Kuramoto-Sivashinsky equation on [-20, 20] by FFT and RK4.

NumPy version of ex105.m (Chapter 10 exercises).

Exercise 10.5. Solve the Kuramoto-Sivashinsky equation
    u_t + (u^2)_x + u_xx + u_xxxx = 0
with periodic boundary conditions on [-L, L], L = 20, and u(x, 0) = exp(-x^2)
(N = 512, dt = 0.001, T = 50). In Fourier space
u_hat_t = (k^2 - k^4) u_hat - i k fft(u^2): the stiff linear term is integrated
exactly with an integrating factor, the nonlinear term by the classical
4th-order Runge-Kutta formula, as in Program 27; E carries u_hat over half a
time step. Wave numbers k < 1 grow, k > 1 decay, and the nonlinear term moves
energy between them: the pulse spreads into a spatio-temporally chaotic
pattern.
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
                                         linewidths=0.5, clip_on=False))


L = 20
N = 2**9
scale = L/np.pi           # scale factor transforming [-pi, pi] --> [-L, L]
x = scale*(2*np.pi/N)*np.arange(-N//2, N//2)
dt = 1e-3
T = 50
nStep = round(T/dt)
nSlide = 100
tSlide = range(1, nStep + 2, round(nStep/nSlide))
nplot = len(tSlide)
t = np.zeros(nplot)
iu = np.exp(-x**2)        # initial condition

# Solution, one row per stored time:
u = np.zeros((nplot, N))
u[0] = iu
# Wave numbers. Bug fix: ex105.m omits /scale and so solves the equation on
# [-pi, pi] (in the variable x/scale), where no Fourier mode grows: the pulse
# just smooths out into a steady bump of height 0.13 instead of chaos.
ko = np.concatenate((np.arange(0, N//2), [0], np.arange(-N//2 + 1, 0)))/scale
ke = np.concatenate((np.arange(0, N//2 + 1), np.arange(-N//2 + 1, 0)))/scale
E = np.exp(0.5*(ke**2 - ke**4)*dt)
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
    # Bug fix: ex105.m has E.*(uhat + 0.5*a2), which makes the scheme only
    # second-order accurate; Program 27 (and ex104.m) have E.*uhat + 0.5*a2.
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

# Plot the solution in time (MATLAB default 3-D view):
fig = plt.figure(figsize=(9, 6), layout='constrained')
ax = fig.add_subplot(projection='3d')
waterfall(ax, x, t, u)
ax.view_init(elev=30, azim=-37.5 - 90)
ax.set(xlim=(-L, L), ylim=(0, T), zlim=(u.min(), u.max()), xlabel='$x$',
       ylabel='$t$', zlabel='$u$')
ax.set_box_aspect((1.4, 1.4, 0.6), zoom=1.0)
ax.grid(False)
plt.show()
