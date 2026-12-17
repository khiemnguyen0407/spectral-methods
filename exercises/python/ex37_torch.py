"""ex37_torch.py - variable-coefficient wave equation with the matrix D_N.

PyTorch version of ex37.m (Chapter 3 exercises).

Exercise 3.7: solve u_t + c(x) u_x = 0 on [0, 2*pi] (periodic), c(x) = 1/5 +
sin^2(x-1), u(x, 0) = exp(-100 (x-1)^2), as in Program 6, but compute the
spectral derivative with the differentiation matrix D_N (N = 256) instead of
the FFT, and time the run:  v^{n+1} = v^{n-1} - 2 dt L v^n,  L = diag(c) D_N,
dt = (5/3)/N, close to the leap-frog stability limit 1/rho(L) (Exercise 9).
"""
import math
import time
import torch
import matplotlib.pyplot as plt

torch.set_default_dtype(torch.float64)        # spectral accuracy needs float64
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def toeplitz(c, r):
    """Toeplitz matrix with first column c and first row r (r[0] is ignored):
    T[i, j] = c[i - j] for i >= j and r[j - i] for j > i."""
    n = len(c)
    vals = torch.cat((r[1:].flip(0), c))
    i = torch.arange(n, device=c.device)
    return vals[i[:, None] - i[None, :] + n - 1]


N = 2**8; h = 2*math.pi/N
j = torch.arange(1, N, device=device)
column = torch.cat((torch.zeros(1, device=device),
                    0.5*(-1.0)**j/torch.tan(j*h/2)))
D = toeplitz(column, column[-torch.arange(N) % N])    # column([1 N:-1:2])

x = h*torch.arange(1, N + 1, device=device); t = 0; dt = (5/3)/N
c = 1/5 + torch.sin(x - 1)**2
# Initial condition:
v = torch.exp(-100*(x - 1)**2)
# Exact solution at t = -dt (the pulse sits at x = 1, where c = 0.2).
# Sign corrected: ex37.m has x - 0.2*dt, which is the solution at t = +dt.
vold = torch.exp(-100*(x + 0.2*dt - 1)**2)

# Time-stepping by leap-frog formula:
tmax = 8; tplot = 0.15
plotgap = round(tplot/dt); dt = tplot/plotgap
nplots = round(tmax/tplot)
data = torch.zeros(nplots + 1, N, device=device); data[0] = v; tdata = [t]
L = torch.diag(c) @ D
tstart = time.perf_counter()
for i in range(nplots):
    for n in range(plotgap):
        t = t + dt
        vnew = vold - 2*dt*L @ v
        vold = v; v = vnew
    data[i + 1] = v; tdata.append(t)
if device.type == 'cuda':
    torch.cuda.synchronize()                  # wait for the GPU before timing
tend = time.perf_counter() - tstart
tdata = torch.tensor(tdata)


def waterfall(ax, x, tdata, data, scale):
    """Curves t + scale*u(x, t); each curve hides the later ones behind it."""
    x, data = x.cpu(), data.cpu()
    base = scale*data.min()
    for z, (t, u) in enumerate(zip(tdata.flip(0), data.flip(0))):
        zorder = 1 + z/len(tdata)            # below the axes frame (zorder 2.5)
        ax.fill_between(x, t + base, t + scale*u, color='w', lw=0, zorder=zorder)
        ax.plot(x, t + scale*u, 'k', lw=0.6, zorder=zorder + 0.5/len(tdata))


fig, ax = plt.subplots(figsize=(9, 5.5), layout='constrained')
waterfall(ax, x, tdata, data, scale=1.5)
ax.set(xlim=(0, 2*math.pi), xlabel='$x$', ylabel='$t$',
       title='Spectral differentiation: no numerical dispersion\n'
             f'$N = {N}$ grid points, running time {tend:.3f} s')
plt.show()
