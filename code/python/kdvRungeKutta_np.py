"""kdvRungeKutta_np.py - KdV equation with step-like (top-hat) initial data.

NumPy version of kdvRungeKutta.m (Chapter 10).

Solves u_t + u u_x + u_xxx = 0 on the periodic interval [-L, L), L = 200*pi,
N = 1024, up to T = 100. Space: Fourier spectral method, the wavenumbers of
[-pi, pi] scaled by pi/L. Time: the scheme of p27 (the .m header says leap frog,
but the code uses this one): integrating factor exp(-i k^3 t) for the stiff
term u_xxx and the classical 4th-order Runge-Kutta formula for the rest. The
initial top hat (u = 2 on [-2L/3, 0], 1.5 elsewhere, edges smoothed over 20h)
breaks up into a rarefaction wave and a dispersive shock wave.
"""
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# Set up grid and initial data:
L = 200*np.pi
N = 2**10
h = L/(N/2)
scale = L/np.pi           # scale factor transforming [-pi, pi] --> [-L, L]
x = scale*(2*np.pi/N)*np.arange(-N//2, N//2)
dt = 0.001; T = 100; nStep = round(T/dt)
nSlide = 100; tSlide = range(1, nStep + 2, round(nStep/nSlide))
nplot = len(tSlide); t = np.zeros(nplot)
u = np.zeros((nplot, N))  # solution, one row per stored time

# Initial condition: regularized step-like (top hat) data.
uL = [2, 1.5]
delta = 20*h
hL = 2*L/3
negIdxL = x <= -hL - delta/2
negIdxR = (x >= -hL + delta/2) & (x <= -delta/2)
posIdx = x >= delta/2
midIdxL = (-hL - delta/2 < x) & (x < -hL + delta/2)
midIdxR = (-delta/2 < x) & (x < delta/2)
iu = np.zeros_like(x)
iu[negIdxL] = uL[1]
iu[negIdxR] = uL[0]
iu[posIdx] = uL[1]
iu[midIdxL] = (uL[0] - uL[1])/delta*(x[midIdxL] + hL) + (uL[0] + uL[1])/2
iu[midIdxR] = (uL[1] - uL[0])/delta*x[midIdxR] + (uL[0] + uL[1])/2
u[0] = iu                 # initial condition is stored as the first row
k = np.concatenate((np.arange(0, N//2), [0], np.arange(-N//2 + 1, 0)))/scale

# Loop for solution:
j = 1
g = -0.5j*dt*k            # u_t + u u_x + u_xxx = 0
ik3 = 1j*k**3
E = np.exp(dt*ik3/2)
E2 = E**2
uhat = np.fft.fft(u[0])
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

# Plot initial condition and last time step, and the solution in time:
fig = plt.figure(figsize=(9, 6.5), layout='constrained')
gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.6])
ax1 = fig.add_subplot(gs[0])
ax1.plot(x, u[0], 'k-.', label='$t = 0$')
ax1.plot(x, u[-1], label=f'$t = {t[-1]:g}$')
ax1.set(xlim=(-L, L), xlabel='$x$', ylabel='$u$')
ax1.legend(loc='upper left')
# Waterfall of every second stored solution (kdvRungeKutta.m passes all times
# but only every second solution to waterfall, which fails; fixed here). Each
# curve has a white 'curtain' below it, so that it hides the curves behind.
ax2 = fig.add_subplot(gs[1], projection='3d')
xs = np.concatenate(([x[0]], x, [x[-1]])); zb = u.min()
verts = [np.column_stack((xs, np.full_like(xs, tj), np.r_[zb, uj, zb]))
         for tj, uj in zip(t[::2], u[::2])]
ax2.add_collection3d(Poly3DCollection(verts, facecolors='w', edgecolors='k',
                                      linewidths=0.5, clip_on=False))
ax2.set(xlim=(-L, L), ylim=(0, T), zlim=(zb, u.max()), xlabel='$x$',
        ylabel='$t$', zlabel='$u$')
ax2.view_init(elev=40, azim=-100)
ax2.set_box_aspect((2.5, 1, 0.45), zoom=1.6)
ax2.grid(False)
plt.show()
