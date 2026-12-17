"""ex74_torch.py - nonlinear BVP u_xx = exp(u), u(-1) = u(1) = 0, by Newton's method.

PyTorch version of ex74.m (Chapter 7 exercises).

Exercise 7.4: solve the problem of Program 14 by Newton iteration instead of
fixed-point iteration.  With D2 = stripped D_N^2 (N = 16), F(v) = D2 v - exp(v)
has the Jacobian J = D2 - diag(exp(v)); each step solves J dv = -F(v) and sets
v = v + dv, until ||dv||/||v|| < 1e-5.  The corrections shrink quadratically.
Exact solution: u(x) = log(2 c^2 / cos^2(c x)), where cos(c) = sqrt(2) c.
"""
import sys
from pathlib import Path
import math
import torch
import matplotlib.pyplot as plt
# The shared helpers (cheb, chebfft) live in code/python:
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'code' / 'python'))
from cheb_torch import cheb

torch.set_default_dtype(torch.float64)        # spectral accuracy needs float64
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

N = 16
D, x = cheb(N, device=device)
D2 = D @ D
D2 = D2[1:N, 1:N]                                   # boundary conditions
u = torch.zeros(N - 1, device=device)

nIter = 200
TOL = 1e-5
normdu = []
for i in range(1, nIter + 1):
    # Compute the Jacobian matrix:
    J = D2 - torch.diag(torch.exp(u))
    # Compute the increment of the solution:
    du = torch.linalg.solve(J, torch.exp(u) - D2 @ u)
    # Update the solution:
    u = u + du
    normdu.append(torch.linalg.norm(du).item()); print(normdu[-1])
    # Check the stop criterion:
    if torch.linalg.norm(du)/torch.linalg.norm(u) < TOL:
        break
zero = torch.zeros(1, device=device)
u = torch.cat((zero, u, zero))

# Exact solution.  ex74.m uses the Mathematica form
# log(c1/2 (tanh^2(sqrt(c1)|x|/2) - 1)) with c1 = -1.38416, which is the same
# as log(2c^2/cos^2(cx)) with c = sqrt(-c1)/2; the 6-digit c1 limited the error
# at x = 0 to about 1e-6.  We compute c from cos(c) = sqrt(2) c instead:
c = 0.6
for _ in range(6):                                  # Newton's method for c
    c = c - (math.cos(c) - math.sqrt(2)*c)/(-math.sin(c) - math.sqrt(2))
xx = torch.linspace(-1, 1, 201)
uexact = torch.log(2*c**2/torch.cos(c*xx)**2)
err0 = abs(math.log(2*c**2) - u[N//2].item())       # x[N//2] = 0

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4.5), layout='constrained')
ax1.plot(x.cpu(), u.cpu(), 'r.', ms=12)
ax1.plot(xx, uexact, 'k', lw=0.8)
ax1.set(title=f'no. steps = {i},  u(0) = {u[N//2]:.14f}', xlabel='$x$')
ax1.text(0, -0.1, f'absolute error at x = 0: {err0:.1e}', ha='center')
ax1.grid(True)
ax2.semilogy(range(1, i + 1), normdu, 'o-', ms=5)
ax2.set(title='Newton corrections (quadratic convergence)', xlabel='step',
        ylabel=r'$\|\delta u\|_2$', xticks=range(1, i + 1))
ax2.grid(True)
plt.show()
