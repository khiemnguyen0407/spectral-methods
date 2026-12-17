"""p34_np.py - Allen-Cahn equation u_t = eps u_xx + u - u^3, u(-1) = -1, u(1) = 1.

NumPy version of p34.m (Chapter 13). Compare p06 and p32.

Chebyshev collocation in x (N = 32), forward Euler in time, eps = 0.01. The
first and last rows of D2 are zeroed, so at x = +-1 the scheme reduces to
u_t = u - u^3, which keeps the boundary values u = +-1 fixed; D2 acts on v - x
(= D2 v, since D2 x = 0). The interfaces between u = -1 and u = 1 are
metastable: they persist for a long time, then the inner bump suddenly vanishes.
"""
import numpy as np
import matplotlib.pyplot as plt
from cheb_np import cheb

# Differentiation matrix and initial data:
N = 32
D, x = cheb(N)
D2 = D @ D                # use full-size matrix
D2[[0, N], :] = 0         # for convenience: ignore the first and last rows
eps = 0.01                # parameter epsilon in the Allen-Cahn equation
if N <= 20:               # chosen time step
    dt = min(0.01, 50*N**-4/eps)
else:
    dt = min(0.01, 10*N**-4/eps)
t = 0
v = 0.53*x + 0.47*np.sin(-1.5*np.pi*x)

# Solve PDE by Euler formula and plot results:
tmax = 100
tplot = 2
nplots = round(tmax/tplot)
plotgap = round(tplot/dt)
dt = tplot/plotgap
xx = np.linspace(-1, 1, 101)
# Lagrange basis functions at xx (see p14): v @ shape_val interpolates v at xx.
shape_val = np.ones((N + 1, len(xx)))
for j in range(N + 1):
    for k in range(N + 1):
        if k != j:
            shape_val[j] *= (xx - x[k])/(x[j] - x[k])
vv = v @ shape_val        # p34.m: polyval(polyfit(x,v,N),xx), same polynomial
plotdata = [vv]
tdata = [t]
for i in range(nplots):
    for n in range(plotgap):
        t = t + dt
        v = v + dt*(eps*D2 @ (v - x) + v - v**3)    # forward Euler
    vv = v @ shape_val    # interpolate onto the finer grid for visualization
    plotdata.append(vv)
    tdata.append(t)
plotdata = np.array(plotdata); tdata = np.array(tdata)

fig = plt.figure(figsize=(9, 6), layout='constrained')
ax = fig.add_subplot(projection='3d')
X, Tt = np.meshgrid(xx, tdata)
ax.plot_surface(X, Tt, plotdata, rstride=1, cstride=1, color='w', edgecolor='k',
                lw=0.3, shade=False)
ax.view_init(elev=55, azim=-60 - 90)              # MATLAB view(-60, 55)
ax.set(xlim=(-1, 1), ylim=(0, tmax), zlim=(1.1*vv.min(), 1.1*vv.max()),
       xlabel='$x$', ylabel='$t$', zlabel='$u$')
plt.show()
