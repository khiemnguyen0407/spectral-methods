"""dnlsRungeKutta_np.py - defocusing nonlinear Schroedinger equation (Fourier + RK4).

NumPy version of dnlsRungeKutta.m (Chapter 3 exercises).

Solves the defocusing NLS  i u_t + (1/2) u_xx - |u|^2 u = 0  on [-L, L]
(periodic), L = pi/sqrt(2), N = 256, up to T = 40 with dt = 1e-3, by the
Fourier spectral method in space and the integrating-factor Runge-Kutta method
(RK4) in time: the linear part uhat_t = -(i/2) k^2 uhat is integrated exactly
(E = exp(-i k^2 dt/4) advances it by dt/2), the nonlinear part -i |u|^2 u by
RK4.  Test case: the plane wave u = A exp(i(kx - omega t)), omega = A^2 + k^2/2.
"""
import numpy as np
import matplotlib.pyplot as plt

# Space-time mesh; the equation is solved on the interval [-L, L]:
L = np.pi/np.sqrt(2)
N = 2**8
h = L/(N/2)
# Display the algorithmic parameters:
print(f'L = {L/np.pi:g}*pi')
print(f'N = 2^{int(np.log2(N))}')
print(f'h = {h:g}')
# Scale factor transforming the Fourier transform on [-pi, pi] to [-L, L]:
gamma = L/np.pi
x = gamma*(2*np.pi/N)*np.arange(-N/2, N/2)
dt = 1e-3;  print(f'dt = {dt:g}')
T = 40;     print(f'T = {T}'); print(f'T/dt = {T/dt:g}')
print(f'dt/h^2 = {dt/h**2:g}')
nstep = round(T/dt)
# Keep the time levels n+1 = 1, 41, 81, ..., nstep+1 (level n+1 is t = n*dt):
nslide = 1000; tSlide = range(1, nstep + 2, round(nstep/nslide))
nplot = len(tSlide); t = np.zeros(nplot)
u = np.zeros((nplot, N), dtype=complex)      # preallocate the solution

# Initial condition: exact periodic solution (plane wave).
A = 2; k = np.sqrt(2); omega = A**2 + k**2/2
t0 = 0; theta0 = k*x - omega*t0
u[0] = A*np.exp(1j*theta0)
theta = k*x - omega*T
uExact = A*np.exp(1j*theta)

# Wave numbers for even-order derivatives (k = N/2 included):
ke = np.concatenate((np.arange(0, N/2 + 1), np.arange(-N/2 + 1, 0)))/gamma

# Loop for wave solution; j = index of the next stored time level.
j = 1
g = -1j*dt
ik2 = 1j*ke**2
E = np.exp(-0.25*dt*ik2)
E2 = E**2
uhat = np.fft.fft(u[0])
# The most interesting code:
for n in range(1, nstep + 1):
    b1 = np.fft.ifft(uhat)
    a1 = g*np.fft.fft(np.abs(b1)**2*b1)
    b2 = np.fft.ifft(E*(uhat + 0.5*a1))
    a2 = g*np.fft.fft(np.abs(b2)**2*b2)
    b3 = np.fft.ifft(E*uhat + 0.5*a2)
    a3 = g*np.fft.fft(np.abs(b3)**2*b3)
    b4 = np.fft.ifft(E2*uhat + E*a3)
    a4 = g*np.fft.fft(np.abs(b4)**2*b4)
    uhat = E2*uhat + (E2*a1 + 2*E*(a2 + a3) + a4)/6

    # Keep the time levels listed in tSlide; stop if the solution blew up
    # (checked only there, not at every step as in the MATLAB code).
    if n + 1 in tSlide:
        if np.isnan(uhat).any():
            print(f'Solution is unstable up to time T = {n*dt:g}')
            break
        u[j] = np.fft.ifft(uhat)
        t[j] = n*dt
        j = j + 1
# This is to know if the solution is numerically stable:
if j == nplot:
    print(f'The solution is stable up to time T = {t[-1]:g}.')
err = np.abs(u[-1] - uExact).max()          # error at t = T
print(f'max|u(T) - uExact| = {err:.2e}')


def waterfall(ax, x, tdata, data, scale):
    """Curves t + scale*u(x, t); each curve hides the later ones behind it."""
    base = scale*data.min()
    for z, (t, u) in enumerate(zip(tdata[::-1], data[::-1])):
        zorder = 1 + z/len(tdata)            # below the axes frame (zorder 2.5)
        ax.fill_between(x, t + base, t + scale*u, color='w', lw=0, zorder=zorder)
        ax.plot(x, t + scale*u, 'k', lw=0.7, zorder=zorder + 0.5/len(tdata))


# Visualization: every 50th stored time level (t = 0, 2, ..., 40).
plotIndex_t = np.arange(0, nplot, 50)
fig, axs = plt.subplots(1, 2, figsize=(9, 6), sharey=True, layout='constrained')
names = [r'$\mathrm{Re}\,u$', r'$\mathrm{Im}\,u$']
for ax, part, name in zip(axs, [u.real, u.imag], names):
    waterfall(ax, x, t[plotIndex_t], part[plotIndex_t], scale=0.35)
    ax.set(xlim=(x[0], x[-1]), xlabel='$x$', title=name)
axs[0].set_ylabel('$t$')
fig.suptitle(f'Defocusing NLS, plane wave: max|u(T) - uExact| = {err:.1e}')
plt.show()
