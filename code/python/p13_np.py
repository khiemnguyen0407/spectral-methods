"""p13_np.py - linear BVP u_xx = f(x), u(-1) = u(1) = 0: spectral method vs. FEM.

NumPy version of p13.m (Chapter 7).

Two right-hand sides, f = exp(4x) and f = x^3, with exact solutions
(exp(4x) - x sinh 4 - cosh 4)/16 and (x^5 - x)/20.  Spectral method: solve
D2 v = f on the interior Chebyshev points, D2 = stripped D_N^2, N = 64.
FEM: linear elements on N+1 equispaced nodes, K u = -F.  Errors are measured
at the nodes and, through each method's interpolant, on a fine grid.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import BarycentricInterpolator
from cheb_np import cheb

fs = [lambda x: np.exp(4*x), lambda x: x**3]              # right-hand sides
exact = [lambda x: (np.exp(4*x) - np.sinh(4)*x - np.cosh(4))/16,
         lambda x: (x**5 - x)/20]
labels = [r'$(e^{4x} - x\sinh 4 - \cosh 4)/16$', r'$(x^5 - x)/20$']

# Spectral method: N = 64, unknowns at the interior points x_1, ..., x_{N-1}
N = 64
D, x = cheb(N)
D2 = D @ D
D2 = D2[1:N, 1:N]                                    # boundary conditions
u_sp = np.zeros((2, N + 1))                          # u = 0 at x = 1 and x = -1
for i, f in enumerate(fs):
    u_sp[i, 1:N] = np.linalg.solve(D2, f(x[1:N]))

# FEM: nElements = N linear elements, nDof = N+1 equispaced nodes p
nDof = N + 1; nElements = N
p = np.linspace(-1, 1, nDof); h = 2/nElements
r, wq = np.polynomial.legendre.leggauss(10)          # Gauss rule on [-1, 1]
shape = np.array([0.5*(1 - r), 0.5*(1 + r)])         # hat functions on [-1, 1]
k = np.zeros((nDof, nDof)); F = np.zeros((nDof, 2))  # stiffness, load vectors
for e in range(nElements):
    k[e:e+2, e:e+2] += 1/h*np.array([[1, -1], [-1, 1]])
    xe = 0.5*(1 - r)*p[e] + 0.5*(1 + r)*p[e+1]       # Gauss points in element e
    for i, f in enumerate(fs):
        F[e:e+2, i] += h/2*shape @ (-wq*f(xe))       # integral of -f(x) phi(x)
u_fem = np.zeros((2, nDof))                          # u = 0 at both ends
u_fem[:, 1:-1] = np.linalg.solve(k[1:-1, 1:-1], F[1:-1]).T   # active dofs

# Max errors at the nodes and on a fine grid (spectral: polynomial interpolant,
# FEM: piecewise-linear interpolant), and plot:
xx = np.linspace(-1, 1, 201)
err = np.zeros((2, 2, 2))                            # [f, method, nodes/fine]
fig, ax = plt.subplots(2, 2, figsize=(9, 4.8), layout='constrained', sharex=True)
for i in range(2):
    for m, (xg, ug) in enumerate([(x, u_sp[i]), (p, u_fem[i])]):
        uu = BarycentricInterpolator(x, ug)(xx) if m == 0 else np.interp(xx, p, ug)
        err[i, m] = [np.abs(ug - exact[i](xg)).max(), np.abs(uu - exact[i](xx)).max()]
        ax[i, m].plot(xx, exact[i](xx), 'k', lw=0.8, label=labels[i])
        ax[i, m].plot(xg, ug, 'r.', ms=6)
        ax[i, m].set_title(f"{['spectral', 'FEM'][m]}, {nDof} points\nmax err: "
                           f"nodes {err[i, m, 0]:.1e}, fine grid {err[i, m, 1]:.1e}",
                           fontsize=11)
        ax[i, m].legend(loc=['upper center', 'upper right'][i], fontsize=10)
        ax[i, m].grid(True)
ax[1, 0].set_xlabel('$x$'); ax[1, 1].set_xlabel('$x$')
plt.show()
