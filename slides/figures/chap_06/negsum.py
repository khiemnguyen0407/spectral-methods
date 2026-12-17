"""negsum.py - error of D_N u for u(x) = exp(x) sin(5x) when the diagonal of
D_N is computed by the negative sum (as in cheb) or by the explicit formulas
of the theorem  (slide "Computing the diagonal")"""
import sys
import numpy as np
import matplotlib.pyplot as plt
sys.path.insert(0, '../code/python')       # run from slides/
from cheb_np import cheb

Ns = 2**np.arange(4, 11)
err_sum, err_formula = [], []
for N in Ns:
    D, x = cheb(N)                             # diagonal by the negative sum
    u = np.exp(x)*np.sin(5*x); uprime = np.exp(x)*(np.sin(5*x) + 5*np.cos(5*x))
    err_sum.append(np.max(np.abs(D @ u - uprime)))
    i = np.arange(1, N)                        # diagonal by explicit formulas
    D[i, i] = -x[i]/(2*(1 - x[i]**2))
    D[0, 0] = (2*N**2 + 1)/6; D[N, N] = -D[0, 0]
    err_formula.append(np.max(np.abs(D @ u - uprime)))

fig, ax = plt.subplots(figsize=(5.2, 3.6), layout='constrained')
ax.loglog(Ns, err_formula, 's-', color='0.5', label='explicit formulas')
ax.loglog(Ns, err_sum, 'o-', color='#c62a3d', label='negative sum')
ax.set(xlabel='$N$', ylabel='maximum error', ylim=(1e-14, 1e-3),
       title=r"error in $u'$ for $u(x) = e^x \sin 5x$")
ax.set_xticks(Ns, [str(n) for n in Ns])
ax.minorticks_off()
ax.legend(fontsize=11); ax.grid(True, which='major')
plt.show()
