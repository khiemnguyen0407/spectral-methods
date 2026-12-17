"""dnlsRungeKutta_torch.py - defocusing nonlinear Schroedinger equation (Fourier + RK4).

PyTorch version of dnlsRungeKutta.m (Chapter 3 exercises).

Solves the defocusing NLS  i u_t + (1/2) u_xx - |u|^2 u = 0  on [-L, L]
(periodic), L = pi/sqrt(2), N = 256, up to T = 40 with dt = 1e-3, by the
Fourier spectral method in space and the integrating-factor Runge-Kutta method
(RK4) in time: the linear part uhat_t = -(i/2) k^2 uhat is integrated exactly
(E = exp(-i k^2 dt/4) advances it by dt/2), the nonlinear part -i |u|^2 u by
RK4.  Test case: the plane wave u = A exp(i(kx - omega t)), omega = A^2 + k^2/2.
"""
import math
import torch
import matplotlib.pyplot as plt

torch.set_default_dtype(torch.float64)        # spectral accuracy needs float64
# CPU on purpose: 40000 time steps on only N = 256 points are bound by the
# per-operation overhead, and a GPU is about 3 times slower here.
device = torch.device('cpu')

# Space-time mesh; the equation is solved on the interval [-L, L]:
L = math.pi/math.sqrt(2)
N = 2**8
h = L/(N/2)
# Display the algorithmic parameters:
print(f'L = {L/math.pi:g}*pi')
print(f'N = 2^{int(math.log2(N))}')
print(f'h = {h:g}')
# Scale factor transforming the Fourier transform on [-pi, pi] to [-L, L]:
gamma = L/math.pi
x = gamma*(2*math.pi/N)*torch.arange(-N/2, N/2, device=device)
dt = 1e-3;  print(f'dt = {dt:g}')
T = 40;     print(f'T = {T}'); print(f'T/dt = {T/dt:g}')
print(f'dt/h^2 = {dt/h**2:g}')
nstep = round(T/dt)
# Keep the time levels n+1 = 1, 41, 81, ..., nstep+1 (level n+1 is t = n*dt):
nslide = 1000; tSlide = range(1, nstep + 2, round(nstep/nslide))
nplot = len(tSlide); t = torch.zeros(nplot)
u = torch.zeros(nplot, N, dtype=torch.complex128, device=device)  # solution

# Initial condition: exact periodic solution (plane wave).
A = 2; k = math.sqrt(2); omega = A**2 + k**2/2
t0 = 0; theta0 = k*x - omega*t0
u[0] = A*torch.exp(1j*theta0)
theta = k*x - omega*T
uExact = A*torch.exp(1j*theta)

# Wave numbers for even-order derivatives (k = N/2 included):
ke = torch.cat((torch.arange(0, N/2 + 1), torch.arange(-N/2 + 1, 0))).to(device)/gamma

# Loop for wave solution; j = index of the next stored time level.
j = 1
g = -1j*dt
ik2 = 1j*ke**2
E = torch.exp(-0.25*dt*ik2)
E2 = E**2
uhat = torch.fft.fft(u[0])
# The most interesting code:
for n in range(1, nstep + 1):
    b1 = torch.fft.ifft(uhat)
    a1 = g*torch.fft.fft(b1.abs()**2*b1)
    b2 = torch.fft.ifft(E*(uhat + 0.5*a1))
    a2 = g*torch.fft.fft(b2.abs()**2*b2)
    b3 = torch.fft.ifft(E*uhat + 0.5*a2)
    a3 = g*torch.fft.fft(b3.abs()**2*b3)
    b4 = torch.fft.ifft(E2*uhat + E*a3)
    a4 = g*torch.fft.fft(b4.abs()**2*b4)
    uhat = E2*uhat + (E2*a1 + 2*E*(a2 + a3) + a4)/6

    # Keep the time levels listed in tSlide; stop if the solution blew up
    # (checked only there, not at every step as in the MATLAB code).
    if n + 1 in tSlide:
        if torch.isnan(uhat).any():
            print(f'Solution is unstable up to time T = {n*dt:g}')
            break
        u[j] = torch.fft.ifft(uhat)
        t[j] = n*dt
        j = j + 1
# This is to know if the solution is numerically stable:
if j == nplot:
    print(f'The solution is stable up to time T = {t[-1]:g}.')
err = (u[-1] - uExact).abs().max().item()   # error at t = T
print(f'max|u(T) - uExact| = {err:.2e}')


def waterfall(ax, x, tdata, data, scale):
    """Curves t + scale*u(x, t); each curve hides the later ones behind it."""
    x, data = x.cpu(), data.cpu()
    base = scale*data.min()
    for z, (t, u) in enumerate(zip(tdata.flip(0), data.flip(0))):
        zorder = 1 + z/len(tdata)            # below the axes frame (zorder 2.5)
        ax.fill_between(x, t + base, t + scale*u, color='w', lw=0, zorder=zorder)
        ax.plot(x, t + scale*u, 'k', lw=0.7, zorder=zorder + 0.5/len(tdata))


# Visualization: every 50th stored time level (t = 0, 2, ..., 40).
plotIndex_t = torch.arange(0, nplot, 50)
fig, axs = plt.subplots(1, 2, figsize=(9, 6), sharey=True, layout='constrained')
names = [r'$\mathrm{Re}\,u$', r'$\mathrm{Im}\,u$']
for ax, part, name in zip(axs, [u.real, u.imag], names):
    waterfall(ax, x, t[plotIndex_t], part[plotIndex_t], scale=0.35)
    ax.set(xlim=(x[0].item(), x[-1].item()), xlabel='$x$', title=name)
axs[0].set_ylabel('$t$')
fig.suptitle(f'Defocusing NLS, plane wave: max|u(T) - uExact| = {err:.1e}')
plt.show()
