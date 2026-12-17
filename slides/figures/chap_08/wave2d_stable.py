"""wave2d_stable.py - Program 20 with the stable time step dt = 6/N^2
(Trefethen's choice).  Same leap frog scheme; u_xx and u_yy are computed here
with the matrix D^2 (identical to the FFT version up to rounding errors)
(slide "Output 20 with a stable time step")"""
import numpy as np
import matplotlib.pyplot as plt
from cheb_np import cheb

N = 48; D, x = cheb(N); D2 = D @ D; y = x
dt = 6/N**2
xx, yy = np.meshgrid(x, y)
plotgap = round((1/3)/dt); dt = (1/3)/plotgap
vv = np.exp(-40*((xx - 0.4)**2 + yy**2)); vvold = vv.copy()

# Polynomial (barycentric) interpolation onto a uniform plotting grid:
xi = np.linspace(-1, 1, 33); d = xi[:, None] - x; hit = (d == 0)
w = (-1.0)**np.arange(N + 1); w[[0, N]] /= 2
L = w/np.where(hit, 1, d); L = L/L.sum(axis=1, keepdims=True)
L = np.where(hit.any(axis=1, keepdims=True), hit, L)
XI, YI = np.meshgrid(xi, xi)

fig, axs = plt.subplots(2, 2, figsize=(9, 7.2), layout='constrained',
                        subplot_kw={'projection': '3d'})
fig.get_layout_engine().set(h_pad=0.3)
for n in range(3*plotgap + 1):
    t = n*dt
    if n % plotgap == 0:
        ax = axs.flat[n//plotgap]
        ax.plot_surface(XI, YI, L @ vv @ L.T, color='w', edgecolor='k',
                        linewidth=0.4, shade=False, rstride=1, cstride=1)
        ax.set(xlim=(-1, 1), ylim=(-1, 1), zlim=(-0.15, 1), xticks=[-1, 0, 1],
               yticks=[-1, 0, 1], zticks=[0, 0.5, 1], xlabel='$x$', ylabel='$y$',
               title=f'$t = {t:.4g}$,  max$|u|$ = {abs(vv).max():.2g}')
        ax.view_init(30, -127.5)
    lap = np.zeros_like(vv)
    lap[1:N, 1:N] = (vv @ D2.T + D2 @ vv)[1:N, 1:N]     # u_xx + u_yy, interior
    vvnew = 2*vv - vvold + dt**2*lap
    vvold = vv; vv = vvnew
plt.show()
