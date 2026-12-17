"""p10_np.py - polynomials and corresponding equipotential curves.

NumPy version of p10.m (Chapter 6).

For N = 16 we form the monic polynomial p(z) = (z - x_0)(z - x_1)...(z - x_N)
whose roots are the N+1 equispaced or Chebyshev points in [-1, 1]. We plot
p(x) on [-1, 1] and the level curves |p(z)| = 10^-4, ..., 10^0 in the complex
plane: the equipotential curves of unit charges placed at the points.
"""
import numpy as np
import matplotlib.pyplot as plt

N = 16
fig, ax = plt.subplots(2, 2, figsize=(9, 6.5), layout='constrained')
for i in range(2):
    if i == 0: s = 'equispaced points'; x = -1 + 2*np.arange(N + 1)/N
    if i == 1: s = 'Chebyshev points'; x = np.cos(np.pi*np.arange(N + 1)/N)
    p = np.poly(x)                        # coefficients of the monic polynomial

    # Plot p(x) over [-1, 1]:
    y = np.linspace(-1, 1, 401)
    q = np.polyval(p, y)
    ax[i, 0].plot(x, 0*x, 'o', mfc='0.5', mec='k', ms=5)
    ax[i, 0].plot(y, q, 'k-', lw=0.8)
    ax[i, 0].set(xticks=np.arange(-1, 1.01, 0.5), title=s)
    ax[i, 0].grid(True)

    # Plot equipotential curves:
    ax[i, 1].plot(x, 0*x, 'o', mfc='0.5', mec='k', ms=5)
    xgrid = np.linspace(-1.4, 1.4, 101)
    ygrid = np.linspace(-1.12, 1.12, 101)
    xx, yy = np.meshgrid(xgrid, ygrid)
    zz = xx + 1j*yy
    pp = np.polyval(p, zz); levels = 10.0**np.arange(-4, 1)
    ax[i, 1].contour(xx, yy, np.abs(pp), levels, colors='k', linewidths=0.8)
    ax[i, 1].set(xlim=(-1.4, 1.4), ylim=(-1.12, 1.12), aspect='equal', title=s)
plt.show()
