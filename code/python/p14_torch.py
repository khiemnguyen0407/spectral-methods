"""p14_torch.py - nonlinear BVP u_xx = exp(u), u(-1) = u(1) = 0 (compare p13).

PyTorch version of p14.m (Chapter 7).

Fixed-point iteration D2 v_new = exp(v_old), v = 0 initially, N = 16, until the
change is below 1e-15.  Exact solution: u(x) = log(2 c^2 / cos^2(c x)), where
c solves cos(c) = sqrt(2) c.  The convergence is linear, with a rate bounded by
1/min|lambda(D2)|, which is close to 4/pi^2.
"""
import math
import torch
import matplotlib.pyplot as plt
from cheb_torch import cheb

torch.set_default_dtype(torch.float64)        # spectral accuracy needs float64
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

N = 16
D, x = cheb(N, device=device)
D2 = D @ D
D2 = D2[1:N, 1:N]                                   # boundary conditions
u = torch.zeros(N - 1, device=device)
change = 1; it = 0; changes = []
while change > 1e-15:                               # fixed-point iteration
    unew = torch.linalg.solve(D2, torch.exp(u))     # unew = inv(D2)*exp(u)
    change = torch.linalg.norm(unew - u, math.inf).item()
    u = unew; it = it + 1; changes.append(change)
lam = torch.linalg.eigvals(D2).real                 # eigenvalues of D2
zero = torch.zeros(1, device=device)
u = torch.cat((zero, u, zero))

# Exact solution; c from cos(c) = sqrt(2) c by Newton's method:
c = 0.6
for _ in range(6):
    c = c - (math.cos(c) - math.sqrt(2)*c)/(-math.sin(c) - math.sqrt(2))
uexact = lambda x: torch.log(2*c**2/torch.cos(c*x)**2)

# Lagrange interpolant p(x) of the grid values (u(x_j) = u_j), on a fine grid:
xx = torch.linspace(-1, 1, 201, device=device)
shape_val = torch.ones(N + 1, len(xx), device=device)
for j in range(N + 1):
    for k in range(N + 1):
        if k != j:
            shape_val[j] *= (xx - x[k])/(x[j] - x[k])
uu = u @ shape_val
err0 = abs(uexact(zero) - u[N//2]).item()          # x[N//2] = 0
errp = (uu - uexact(xx)).abs().max().item()

steps = torch.arange(1, it + 1)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4.5), layout='constrained')
ax1.plot(xx.cpu(), uexact(xx).cpu(), 'k', lw=0.8, label='exact $u(x)$')
ax1.plot(xx.cpu(), uu.cpu(), 'r--', lw=1.2, label='interpolant $p(x)$')
ax1.plot(x.cpu(), u.cpu(), 'r.', ms=12, label='$v_j$')
ax1.set(title=f'no. steps = {it},  u(0) = {u[N//2]:.14f}', xlabel='$x$')
ax1.text(-0.65, -0.12, f'error at x = 0: {err0:.1e}\nmax|p - u|: {errp:.1e}')
ax1.legend(loc='upper center'); ax1.grid(True)
ax2.semilogy(steps, changes, 'o', ms=4, label=r'$\|v_{new} - v_{old}\|_\infty$')
ax2.semilogy(steps, (1/lam.abs().min().cpu())**steps, '--',
             label=r'$(1/\min|\lambda|)^{k}$')
ax2.set(title='Convergence of the fixed-point iteration', xlabel='step $k$')
ax2.legend(); ax2.grid(True)
plt.show()
