"""p20_torch.py - second-order wave equation in 2D via the FFT (compare p19).

PyTorch version of p20.m (Chapter 8).

u_tt = u_xx + u_yy on [-1,1]^2, u = 0 on the boundary, leap frog in time.
Along each grid line, with W1, W2 the 1st and 2nd theta-derivatives (FFT),
    u_xx = W2/(1 - x^2) - x W1/(1 - x^2)^(3/2)     (likewise u_yy).
dt = 6.6/N^2 is just above the stability limit (about 6.5/N^2 in 2D).
"""
import math
import torch
import matplotlib.pyplot as plt

torch.set_default_dtype(torch.float64)        # spectral accuracy needs float64
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Grid and initial data (rows of vv <-> y, columns <-> x, as in MATLAB):
N = 48; x = torch.cos(math.pi*torch.arange(N + 1, device=device)/N); y = x.clone()
dt = 6.6/N**2
xx, yy = torch.meshgrid(x, y, indexing='xy')
plotgap = round((1/3)/dt); dt = (1/3)/plotgap
vv = torch.exp(-40*((xx - 0.4)**2 + yy**2))
vvold = vv.clone()                   # u_t(x,y,0) = 0: take u(-dt) = u(0)
ii = torch.arange(1, N, device=device)                     # interior indices
k1 = torch.cat((torch.arange(N), torch.zeros(1), torch.arange(1 - N, 0))).to(device)
k2 = torch.cat((torch.arange(N + 1), torch.arange(1 - N, 0))).to(device)**2


def d2x(vv):
    """2nd derivative wrt x in each interior row of vv, via FFT in theta."""
    V = torch.cat((vv[1:N, :], vv[1:N, 1:N].flip(1)), dim=1)   # even extension
    U = torch.fft.fft(V, dim=1).real
    W1 = torch.fft.ifft(1j*k1*U, dim=1).real         # diff wrt theta
    W2 = torch.fft.ifft(-k2*U, dim=1).real           # diff^2 wrt theta
    uxx = torch.zeros(N + 1, N + 1, device=vv.device)
    uxx[1:N, 1:N] = W2[:, ii]/(1 - x[ii]**2) - x[ii]*W1[:, ii]/(1 - x[ii]**2)**1.5
    return uxx


# Plots on a uniform grid xi (spacing 1/16): L @ v interpolates v by the
# polynomial (barycentric formula) instead of MATLAB's interp2 'spline'.
xi = torch.linspace(-1, 1, 33, device=device); d = xi[:, None] - x; hit = (d == 0)
w = (-1.0)**torch.arange(N + 1, device=device); w[[0, N]] /= 2   # barycentric weights
L = w/torch.where(hit, 1.0, d); L = L/L.sum(dim=1, keepdim=True)
L = torch.where(hit.any(dim=1, keepdim=True), hit.double(), L)  # rows where xi = x_j
fig, axs = plt.subplots(2, 2, figsize=(9, 7.2), layout='constrained',
                        subplot_kw={'projection': '3d'})
fig.get_layout_engine().set(h_pad=0.3)

# Time-stepping by leap frog formula:
for n in range(3*plotgap + 1):
    t = n*dt
    if n % plotgap == 0:             # plots at multiples of t = 1/3
        vvv = (L @ vv @ L.T).cpu()
        ax = axs.flat[n//plotgap]
        vvv[(vvv < -0.15) | (vvv > 1)] = math.nan       # clip, as MATLAB does
        ax.plot_wireframe(*torch.meshgrid(xi.cpu(), xi.cpu(), indexing='xy'), vvv,
                          color='k', lw=0.5)
        ax.set(xlim=(-1, 1), ylim=(-1, 1), zlim=(-0.15, 1), xticks=[-1, 0, 1],
               yticks=[-1, 0, 1], zticks=[0, 0.5, 1], xlabel='$x$', ylabel='$y$',
               title=f'$t = {t:.4g}$,  max$|u|$ = {vv.abs().max().item():.2g}')
        ax.view_init(30, -127.5)       # MATLAB's default view(-37.5, 30)
    uxx = d2x(vv)                    # 2nd derivs wrt x in each row
    uyy = d2x(vv.T).T                # 2nd derivs wrt y in each column (y = x)
    vvnew = 2*vv - vvold + dt**2*(uxx + uyy)
    vvold = vv; vv = vvnew
plt.show()
