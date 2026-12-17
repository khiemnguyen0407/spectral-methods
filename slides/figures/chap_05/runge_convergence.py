"""runge_convergence.py - maximum error of polynomial interpolation of
u(x) = 1/(1 + 16x^2) in N + 1 equispaced and Chebyshev points, with the
rates predicted by potential theory: K^(-N), K = (1 + sqrt(17))/4, for
Chebyshev points and exp(N (phi(1) - phi(i/4))) for equispaced points
(slide "The Runge function: convergence and divergence")"""
import numpy as np
import matplotlib.pyplot as plt


def bary(x, f, xx):
    """Barycentric form of the polynomial interpolant through (x_j, f_j)."""
    w = 1/np.prod(x[:, None] - x[None, :] + np.eye(len(x)), axis=1)
    d = xx[:, None] - x[None, :]
    exact = d == 0                                # xx coincides with a node
    d[exact] = 1.0
    p = (w*f/d).sum(1)/(w/d).sum(1)
    i, j = np.nonzero(exact)
    p[i] = f[j]
    return p


u = lambda x: 1/(1 + 16*x**2)
xx = np.linspace(-1, 1, 2001)
Ns = np.arange(2, 61, 2)
err = {'equispaced': [], 'Chebyshev': []}
for N in Ns:
    for name, x in [('equispaced', -1 + 2*np.arange(N + 1)/N),
                    ('Chebyshev', np.cos(np.pi*np.arange(N + 1)/N))]:
        err[name].append(np.max(np.abs(u(xx) - bary(x, u(x), xx))))

K = (1 + np.sqrt(17))/4                           # Chebyshev: error ~ K^(-N)
z = 0.25j                                         # equispaced: error ~ G^N
G = np.exp(np.log(2) - 0.5*np.real((z + 1)*np.log(z + 1) - (z - 1)*np.log(z - 1)))
fig, ax = plt.subplots(figsize=(7.5, 3.6), layout='constrained')
ax.semilogy(Ns, err['equispaced'], 's', color='#c62a3d', label='equispaced points')
ax.semilogy(Ns, err['Chebyshev'], 'o', color='#3a32a6', label='Chebyshev points')
ax.semilogy(Ns, K**-Ns.astype(float), '--', color='#3a32a6',
            label=rf'$K^{{-N}},\ K = (1 + \sqrt{{17}})/4 \approx {K:.2f}$')
ax.semilogy(Ns, 0.02*G**Ns.astype(float), '--', color='#c62a3d',
            label=rf'$\propto e^{{N(\phi(1) - \phi(i/4))}} \approx {G:.2f}^N$')
ax.set(xlabel='$N$', ylabel='max error')
ax.grid(True, which='major', alpha=0.4)
ax.legend(frameon=False, fontsize=11, loc='upper left')
plt.show()
