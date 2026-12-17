"""p06_torch.py - variable-coefficient wave equation (spectral and FD).

PyTorch version of p06.m (Chapter 3).

Solves u_t + c(x) u_x = 0 on [0, 2*pi] (periodic), with c(x) = 1/5 + sin^2(x-1)
and u(x, 0) = exp(-100 (x-1)^2), by the leap-frog formula
    v^{n+1} = v^{n-1} - 2 dt c(x) w^n,    w^n = approximation of u_x(x, t_n),
where w^n is the spectral derivative (computed by FFT, N = 1024) or the
centred difference (v_{j+1} - v_{j-1})/(2h)  (N = 128, 256, 512).
"""
import math
import torch
import matplotlib.pyplot as plt

torch.set_default_dtype(torch.float64)        # spectral accuracy needs float64
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

tmax = 50; tplot = 0.5           # p06.m: tplot = 0.15 (too many curves to see)


def solve(N, method):
    """Leap-frog solution on N points: x, tdata and data (one row per time)."""
    # Grid, variable coefficient, and initial data:
    h = 2*math.pi/N; x = h*torch.arange(1, N + 1, device=device); t = 0
    # One time step for all runs. p06.m takes dt = 6/N^2 for finite differences
    # (2.2 million steps for N = 512); the curves change by less than 0.02.
    dt = 1.7/N
    c = 1/5 + torch.sin(x - 1)**2
    v = torch.exp(-100*(x - 1)**2)
    # Exact solution at t = -dt (the pulse sits at x = 1, where c = 0.2).
    # Sign corrected: p06.m has x - 0.2*dt, which is the solution at t = +dt.
    vold = torch.exp(-100*(x + 0.2*dt - 1)**2)

    # Time-stepping by leap-frog formula:
    plotgap = round(tplot/dt); dt = tplot/plotgap
    nplots = round(tmax/tplot)
    data = [v]; tdata = [t]
    k = torch.cat((torch.arange(0, N//2), torch.zeros(1),
                   torch.arange(-N//2 + 1, 0))).to(device)
    for i in range(nplots):
        for n in range(plotgap):
            t = t + dt
            if method == 'spectral':
                w = torch.fft.ifft(1j*k*torch.fft.fft(v)).real
            else:                # periodic: v_0 = v_N, v_{N+1} = v_1
                w = (torch.roll(v, -1) - torch.roll(v, 1))/(2*h)
            vnew = vold - 2*dt*c*w
            vold = v; v = vnew
        data.append(v); tdata.append(t)
    return x, torch.tensor(tdata), torch.stack(data)


def waterfall(ax, x, tdata, data, scale=3):
    """Curves t + scale*u(x, t); each curve hides the later ones behind it."""
    x, data = x.cpu(), data.cpu()
    for z, (t, u) in enumerate(zip(tdata.flip(0), data.flip(0))):
        ax.fill_between(x, t, t + scale*u, color='w', lw=0, zorder=2*z)
        ax.plot(x, t + scale*u, 'k', lw=0.6, zorder=2*z + 1)


# Three finite-difference runs and one spectral run:
runs = [(128, 'finite differences'), (256, 'finite differences'),
        (512, 'finite differences'), (1024, 'spectral')]
fig, axs = plt.subplots(2, 2, figsize=(9, 5.2), sharex=True, sharey=True,
                        layout='constrained')
peaks = []                       # max of u at t = tmax (exact value: 1)
for ax, (N, method) in zip(axs.flat, runs):
    x, tdata, data = solve(N, method)
    peaks.append(data[-1].max().item())
    waterfall(ax, x, tdata, data)
    ax.set(title=f'{method}, $N = {N}$  (peak {peaks[-1]:.2f})',
           xlim=(0, 2*math.pi))
fig.supxlabel('$x$'); fig.supylabel('$t$')
plt.show()
