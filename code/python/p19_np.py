"""p19_np.py - second-order wave equation on a Chebyshev grid (compare p06).

NumPy version of p19.m (Chapter 8).

u_tt = u_xx on -1 < x < 1 with u(-1) = u(1) = 0.  Leap frog in time,
    v^{n+1} = 2 v^n - v^{n-1} + dt^2 w^n,
where w^n ~ u_xx is computed by applying chebfft twice.  The time step
dt = 9.5/N^2 is just above the stability limit (about 9.2/N^2).
"""
import numpy as np
import matplotlib.pyplot as plt
from chebfft_np import chebfft

N = 128
x = np.cos(np.pi*np.arange(N + 1)/N)
dt = 9.5/N**2

# Initial conditions: left-moving pulse u = exp(-200 (x + t)^2) at t = 0, -dt.
v = np.exp(-200*x**2)
vold = np.exp(-200*(x - dt)**2)

# Time-stepping by the leap frog formula:
tmax = 0.1; tplot = 0.005
plotgap = round(tplot/dt); nplots = round(tmax/tplot)
plotdata = np.zeros((nplots + 1, N + 1)); plotdata[0] = v
tdata = np.zeros(nplots + 1)
for i in range(1, nplots + 1):
    for n in range(plotgap):
        w = chebfft(chebfft(v))
        w[0] = 0; w[N] = 0                       # boundary conditions u(+-1) = 0
        vnew = 2*v - vold + dt**2*w
        vold = v; v = vnew
    plotdata[i] = v; tdata[i] = dt*i*plotgap

# Plot results: waterfall clipped to |u| <= 2 (as in MATLAB), and max|u|:
fig = plt.figure(figsize=(10, 5), layout='constrained')
gs = fig.add_gridspec(1, 2, width_ratios=[1.6, 1])
ax = fig.add_subplot(gs[0], projection='3d')
for t, u in zip(tdata, plotdata):
    ax.plot(x, np.full(N + 1, t), np.where(abs(u) <= 2, u, np.nan), 'k', lw=0.8)
ax.set(xlim=(-1, 1), ylim=(0, tdata[-1]), zlim=(-2, 2), xticks=[-1, 0, 1],
       zticks=[-2, 0, 2], xlabel='$x$', ylabel='$t$', title='$u(x, t)$')
ax.view_init(elev=40, azim=-60); ax.grid(False)
ax.set_box_aspect((1.3, 1.6, 0.7), zoom=1.15)
ax2 = fig.add_subplot(gs[1])
ax2.semilogy(tdata, np.max(abs(plotdata), axis=1), 'k.-')
ax2.set(xlabel='$t$', title=r'$\max_j |v_j(t)|$')
ax2.grid(True)
plt.show()
