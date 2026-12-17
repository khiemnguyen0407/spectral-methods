"""p14_np.py - nonlinear BVP u_xx = exp(u), u(-1) = u(1) = 0 (compare p13).

NumPy version of p14.m (Chapter 7).

Fixed-point iteration D2 v_new = exp(v_old), v = 0 initially, N = 16, until the
change is below 1e-15.  Exact solution: u(x) = log(2 c^2 / cos^2(c x)), where
c solves cos(c) = sqrt(2) c.  The convergence is linear, with a rate bounded by
1/min|lambda(D2)|, which is close to 4/pi^2.
"""
import numpy as np
import matplotlib.pyplot as plt
from cheb_np import cheb

N = 16
D, x = cheb(N)
D2 = D @ D
D2 = D2[1:N, 1:N]                                   # boundary conditions
u = np.zeros(N - 1)
change = 1; it = 0; changes = []
while change > 1e-15:                               # fixed-point iteration
    unew = np.linalg.solve(D2, np.exp(u))           # unew = inv(D2)*exp(u)
    change = np.linalg.norm(unew - u, np.inf)
    u = unew; it = it + 1; changes.append(change)
lam = np.linalg.eigvals(D2).real                    # eigenvalues of D2
u = np.concatenate(([0], u, [0]))

# Exact solution; c from cos(c) = sqrt(2) c by Newton's method:
c = 0.6
for _ in range(6):
    c = c - (np.cos(c) - np.sqrt(2)*c)/(-np.sin(c) - np.sqrt(2))
uexact = lambda x: np.log(2*c**2/np.cos(c*x)**2)

# Lagrange interpolant p(x) of the grid values (u(x_j) = u_j), on a fine grid:
xx = np.linspace(-1, 1, 201)
shape_val = np.ones((N + 1, len(xx)))
for j in range(N + 1):
    for k in range(N + 1):
        if k != j:
            shape_val[j] *= (xx - x[k])/(x[j] - x[k])
uu = u @ shape_val
err0 = abs(uexact(0.0) - u[N//2])                   # x[N//2] = 0
errp = np.abs(uu - uexact(xx)).max()

steps = np.arange(1, it + 1)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4.5), layout='constrained')
ax1.plot(xx, uexact(xx), 'k', lw=0.8, label='exact $u(x)$')
ax1.plot(xx, uu, 'r--', lw=1.2, label='interpolant $p(x)$')
ax1.plot(x, u, 'r.', ms=12, label='$v_j$')
ax1.set(title=f'no. steps = {it},  u(0) = {u[N//2]:.14f}', xlabel='$x$')
ax1.text(-0.65, -0.12, f'error at x = 0: {err0:.1e}\nmax|p - u|: {errp:.1e}')
ax1.legend(loc='upper center'); ax1.grid(True)
ax2.semilogy(steps, changes, 'o', ms=4, label=r'$\|v_{new} - v_{old}\|_\infty$')
ax2.semilogy(steps, (1/np.abs(lam).min())**steps, '--',
             label=r'$(1/\min|\lambda|)^{k}$')
ax2.set(title='Convergence of the fixed-point iteration', xlabel='step $k$')
ax2.legend(); ax2.grid(True)
plt.show()
