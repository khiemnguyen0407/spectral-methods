"""p21_np.py - eigenvalues of the Mathieu operator -u_xx + 2q cos(2x) u.

NumPy version of p21.m (Chapter 9).

On the periodic grid x_j = j*h, h = 2*pi/N, N = 256, the spectral second
derivative D2 is the symmetric Toeplitz matrix with first column
    -pi^2/(3h^2) - 1/6,   -(-1)^k / (2 sin^2(kh/2)),   k = 1, ..., N-1.
For q = 0, 0.5, ..., 15 we plot the 11 smallest eigenvalues of
-D2 + 2q diag(cos 2x): the Mathieu characteristic values a_0 < b_1 < a_1 < ...
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import toeplitz

N = 2**8
h = 2*np.pi/N
x = h*np.arange(1, N + 1)
k = np.arange(1, N)
D2 = toeplitz(np.concatenate(([-np.pi**2/(3*h**2) - 1/6],
                              -0.5*(-1.0)**k/np.sin(h*k/2)**2)))

qq = np.linspace(0, 15, 31)                       # 0:0.5:15
data = []
for q in qq:
    eigVector = np.linalg.eigvalsh(-D2 + 2*q*np.diag(np.cos(2*x)))  # sorted
    data.append(eigVector[:11])
data = np.array(data)

fig, ax = plt.subplots(figsize=(9, 5.5), layout='constrained')
ax.set_prop_cycle(color=['k', 'k'], linestyle=['-', '--'])  # alternate - and --
ax.plot(qq, data, lw=0.8)
ax.set(xlabel='$q$', ylabel=r'$\lambda$', xlim=(qq[0], qq[-1]), ylim=(-24, 32),
       yticks=range(-24, 33, 4), title='Mathieu eigenvalues')
plt.show()
