"""ex37_np.py - variable-coefficient wave equation with the matrix D_N.

NumPy version of ex37.m (Chapter 3 exercises).

Exercise 3.7: solve u_t + c(x) u_x = 0 on [0, 2*pi] (periodic), c(x) = 1/5 +
sin^2(x-1), u(x, 0) = exp(-100 (x-1)^2), as in Program 6, but compute the
spectral derivative with the differentiation matrix D_N (N = 256) instead of
the FFT, and time the run:  v^{n+1} = v^{n-1} - 2 dt L v^n,  L = diag(c) D_N,
dt = (5/3)/N, close to the leap-frog stability limit 1/rho(L) (Exercise 9).
"""
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import toeplitz

N = 2**8; h = 2*np.pi/N
column = np.concatenate(([0], 0.5*(-1.0)**np.arange(1, N)
                              / np.tan(np.arange(1, N)*h/2)))
D = toeplitz(column, column[np.r_[0, N-1:0:-1]])      # column([1 N:-1:2])

x = h*np.arange(1, N + 1); t = 0; dt = (5/3)/N
c = 1/5 + np.sin(x - 1)**2
# Initial condition:
v = np.exp(-100*(x - 1)**2)
# Exact solution at t = -dt (the pulse sits at x = 1, where c = 0.2).
# Sign corrected: ex37.m has x - 0.2*dt, which is the solution at t = +dt.
vold = np.exp(-100*(x + 0.2*dt - 1)**2)

# Time-stepping by leap-frog formula:
tmax = 8; tplot = 0.15
plotgap = round(tplot/dt); dt = tplot/plotgap
nplots = round(tmax/tplot)
data = np.zeros((nplots + 1, N)); data[0] = v; tdata = [t]
L = np.diag(c) @ D
tstart = time.perf_counter()
for i in range(nplots):
    for n in range(plotgap):
        t = t + dt
        vnew = vold - 2*dt*L @ v
        vold = v; v = vnew
    data[i + 1] = v; tdata.append(t)
tend = time.perf_counter() - tstart
tdata = np.array(tdata)


def waterfall(ax, x, tdata, data, scale):
    """Curves t + scale*u(x, t); each curve hides the later ones behind it."""
    base = scale*data.min()
    for z, (t, u) in enumerate(zip(tdata[::-1], data[::-1])):
        zorder = 1 + z/len(tdata)            # below the axes frame (zorder 2.5)
        ax.fill_between(x, t + base, t + scale*u, color='w', lw=0, zorder=zorder)
        ax.plot(x, t + scale*u, 'k', lw=0.6, zorder=zorder + 0.5/len(tdata))


fig, ax = plt.subplots(figsize=(9, 5.5), layout='constrained')
waterfall(ax, x, tdata, data, scale=1.5)
ax.set(xlim=(0, 2*np.pi), xlabel='$x$', ylabel='$t$',
       title='Spectral differentiation: no numerical dispersion\n'
             f'$N = {N}$ grid points, running time {tend:.3f} s')
plt.show()
