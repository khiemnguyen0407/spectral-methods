"""eig_accuracy.py - relative error of the eigenvalues of the stripped matrix
D_N^2 (N = 60) against the exact values -n^2 pi^2/4, with the number of points
per wavelength 4N/(pi n)  (slide "How many eigenvalues are accurate?")"""
import sys
import numpy as np
import matplotlib.pyplot as plt
sys.path.insert(0, '../code/python')
from cheb_np import cheb

red, blue = '#c62a3d', '#3a32a6'
N = 60
D, x = cheb(N)
D2 = (D @ D)[1:N, 1:N]
lam = np.sort(np.linalg.eigvals(D2).real)[::-1]     # -2.47, -9.87, ...
n = np.arange(1, N)
relerr = np.abs(lam/(-n**2*np.pi**2/4) - 1)

fig, ax = plt.subplots(figsize=(8, 3.6), layout='constrained')
ax.semilogy(n, np.maximum(relerr, 1e-17), 'o', color=blue, ms=4)
ax.axvline(4*N/np.pi**2, color=red, ls='--')
ax.text(4*N/np.pi**2 + 0.7, 1e-15, r'$\pi$ points per wavelength', color=red,
        fontsize=12)
ax.set(xlabel='mode number $n$', ylabel='relative error', ylim=(1e-17, 1e2),
       xlim=(0, N))
ax.grid(True)
top = ax.secondary_xaxis('top', functions=(lambda m: 4*N/(np.pi*np.maximum(m, 1e-9)),
                                           lambda p: 4*N/(np.pi*np.maximum(p, 1e-9))))
top.set_xticks([20, 8, 5, 4, np.pi, 2.5, 2, 1.5],
               ['20', '8', '5', '4', r'$\pi$', '2.5', '2', '1.5'])
top.set_xlabel('points per wavelength at the centre, $4N/(\\pi n)$')
plt.show()
