"""p20_np.py - second-order wave equation in 2D via the FFT (compare p19).

NumPy version of p20.m (Chapter 8).

u_tt = u_xx + u_yy on [-1,1]^2, u = 0 on the boundary, leap frog in time.
Along each grid line, with W1, W2 the 1st and 2nd theta-derivatives (FFT),
    u_xx = W2/(1 - x^2) - x W1/(1 - x^2)^(3/2)     (likewise u_yy).
dt = 6.6/N^2 is just above the stability limit (about 6.5/N^2 in 2D).
"""
import numpy as np
import matplotlib.pyplot as plt

# Grid and initial data (rows of vv <-> y, columns <-> x, as in MATLAB):
N = 48; x = np.cos(np.pi*np.arange(N + 1)/N); y = x.copy()
dt = 6.6/N**2
xx, yy = np.meshgrid(x, y)
plotgap = round((1/3)/dt); dt = (1/3)/plotgap
vv = np.exp(-40*((xx - 0.4)**2 + yy**2))
vvold = vv.copy()                    # u_t(x,y,0) = 0: take u(-dt) = u(0)
ii = np.arange(1, N)                 # interior indices
k1 = np.r_[0:N, 0, 1 - N:0]          # wavenumbers, Nyquist set to 0
k2 = np.r_[0:N + 1, 1 - N:0]**2


def d2x(vv):
    """2nd derivative wrt x in each interior row of vv, via FFT in theta."""
    V = np.hstack((vv[1:N, :], vv[1:N, N - 1:0:-1]))  # even extension
    U = np.fft.fft(V, axis=1).real
    W1 = np.fft.ifft(1j*k1*U, axis=1).real           # diff wrt theta
    W2 = np.fft.ifft(-k2*U, axis=1).real             # diff^2 wrt theta
    uxx = np.zeros((N + 1, N + 1))
    uxx[1:N, 1:N] = W2[:, ii]/(1 - x[ii]**2) - x[ii]*W1[:, ii]/(1 - x[ii]**2)**1.5
    return uxx


# Plots on a uniform grid xi (spacing 1/16): L @ v interpolates v by the
# polynomial (barycentric formula) instead of MATLAB's interp2 'spline'.
xi = np.linspace(-1, 1, 33); d = xi[:, None] - x; hit = (d == 0)
w = (-1.0)**np.arange(N + 1); w[[0, N]] /= 2      # barycentric weights
L = w/np.where(hit, 1, d); L = L/L.sum(axis=1, keepdims=True)
L = np.where(hit.any(axis=1, keepdims=True), hit, L)   # rows where xi = x_j
fig, axs = plt.subplots(2, 2, figsize=(9, 7.2), layout='constrained',
                        subplot_kw={'projection': '3d'})
fig.get_layout_engine().set(h_pad=0.3)

# Time-stepping by leap frog formula:
for n in range(3*plotgap + 1):
    t = n*dt
    if n % plotgap == 0:             # plots at multiples of t = 1/3
        vvv = L @ vv @ L.T
        ax = axs.flat[n//plotgap]
        vvv[(vvv < -0.15) | (vvv > 1)] = np.nan       # clip, as MATLAB does
        ax.plot_wireframe(*np.meshgrid(xi, xi), vvv, color='k', lw=0.5)
        ax.set(xlim=(-1, 1), ylim=(-1, 1), zlim=(-0.15, 1), xticks=[-1, 0, 1],
               yticks=[-1, 0, 1], zticks=[0, 0.5, 1], xlabel='$x$', ylabel='$y$',
               title=f'$t = {t:.4g}$,  max$|u|$ = {abs(vv).max():.2g}')
        ax.view_init(30, -127.5)       # MATLAB's default view(-37.5, 30)
    uxx = d2x(vv)                    # 2nd derivs wrt x in each row
    uyy = d2x(vv.T).T                # 2nd derivs wrt y in each column (y = x)
    vvnew = 2*vv - vvold + dt**2*(uxx + uyy)
    vvold = vv; vv = vvnew
plt.show()
