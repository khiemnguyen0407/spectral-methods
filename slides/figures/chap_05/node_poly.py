"""node_poly.py - |p(x)| on [-1, 1] for a monic polynomial of degree N = 20
with equispaced and with Chebyshev-distributed roots, compared with the
potential-theory estimate exp(N phi(x))  (slide "Equispaced versus Chebyshev roots")"""
import numpy as np
import matplotlib.pyplot as plt

N = 20
xx = np.linspace(-1, 1, 4001)
roots = {'equispaced roots': -1 + (2*np.arange(1, N + 1) - 1)/N,
         'Chebyshev roots': np.cos((2*np.arange(1, N + 1) - 1)*np.pi/(2*N))}
with np.errstate(divide='ignore', invalid='ignore'):
    a, b = (1 + xx)*np.log(1 + xx), (1 - xx)*np.log(1 - xx)
phi = {'equispaced roots': -1 + 0.5*(np.nan_to_num(a) + np.nan_to_num(b)),
       'Chebyshev roots': -np.log(2)*np.ones_like(xx)}

fig, axs = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True, layout='constrained')
for ax, (name, r) in zip(axs, roots.items()):
    p = np.prod(xx[:, None] - r[None, :], axis=1)
    ax.semilogy(xx, np.abs(p), color='#3a32a6', lw=1)
    ax.semilogy(xx, np.exp(N*phi[name]), '--', color='#c62a3d', lw=2,
                label=r'$e^{N\phi(x)}$')
    ax.set(title=f'{name}, $N = {N}$', xlabel='$x$', ylim=(1e-11, 1e-2))
    ax.grid(True, which='major', alpha=0.4)
axs[0].set_ylabel('$|p(x)|$')
axs[0].legend(loc='upper center', frameon=False, fontsize=13)
plt.show()
