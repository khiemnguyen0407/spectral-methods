"""p35_np.py - Allen-Cahn equation as in p34, with boundary conditions imposed
explicitly ("method (II)").

NumPy version of p35.m (Chapter 13).

u_t = eps u_xx + u - u^3, eps = 0.01, Chebyshev collocation (N = 64) and
forward Euler. After each time step the boundary values are overwritten:
u(1, t) = 1 + sin^2(t/5) (time dependent) and u(-1, t) = -1.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import BarycentricInterpolator
from cheb_np import cheb

# Differentiation matrix and initial data:
N = 2**6
D, x = cheb(N)
D2 = D @ D
eps = 0.01                # parameter epsilon in the Allen-Cahn equation
if N <= 20:               # chosen time step
    dt = min(0.01, 50*N**-4/eps)
elif N > 20 and N <= 32:
    dt = min(0.01, 10*N**-4/eps)
else:
    dt = min(0.01, 5*N**-4/eps)
t = 0
v = .53*x + .47*np.sin(-1.5*np.pi*x)

# Solve PDE by Euler formula and plot results:
tmax = 100
tplot = 2
nplots = round(tmax/tplot)
plotgap = round(tplot/dt)
dt = tplot/plotgap
xx = np.linspace(-1, 1, 101)
# p35.m uses polyval(polyfit(x,v,N),xx); for N = 64 the monomial fit is badly
# conditioned, so the same polynomial is evaluated by the barycentric formula.
vv = BarycentricInterpolator(x, v)(xx)
plotdata = [vv]
tdata = [t]
for i in range(nplots):
    for n in range(plotgap):
        t = t + dt
        v = v + dt*(eps*D2 @ v + v - v**3)          # forward Euler
        v[0] = 1 + np.sin(t/5)**2                   # BC at the rightmost point
        v[-1] = -1                                  # BC at the leftmost point
    vv = BarycentricInterpolator(x, v)(xx)          # store at desired times
    plotdata.append(vv)
    tdata.append(t)
plotdata = np.array(plotdata); tdata = np.array(tdata)

fig = plt.figure(figsize=(9, 6), layout='constrained')
ax = fig.add_subplot(projection='3d')
X, Tt = np.meshgrid(xx, tdata)
ax.plot_surface(X, Tt, plotdata, rstride=1, cstride=1, color='w', edgecolor='k',
                lw=0.3, shade=False)
ax.view_init(elev=55, azim=-60 - 90)              # MATLAB view(-60, 55)
ax.set(xlim=(-1, 1), ylim=(0, tmax), zlim=(-1, 2), xlabel='$x$', ylabel='$t$',
       zlabel='$u$')
plt.show()
