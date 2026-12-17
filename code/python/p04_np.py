"""p04_np.py - periodic spectral differentiation with a matrix.

NumPy version of p04.m (Chapter 3).

On the grid x_j = j*h, h = 2*pi/N, the spectral differentiation matrix D is
circulant with first column c_0 = 0, c_j = (1/2) (-1)^j cot(j h/2).  With
N = 24 points, D differentiates v(x) = exp(sin(x)) almost to machine
precision, while centred finite differences are only accurate to O(h^2).
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import circulant

# Set up grid and differentiation matrix:
N = 24; h = 2*np.pi/N; x = h*np.arange(1, N + 1)
j_vector = np.arange(1, N)
column = np.concatenate(([0.0], 0.5*(-1.0)**j_vector/np.tan(j_vector*h/2)))
D = circulant(column)                # = toeplitz(column, row) in p04.m

# Differentiation of exp(sin(x)):
v = np.exp(np.sin(x))
vprime = np.cos(x)*v

# Finite differences: centred inside, one-sided at the two ends:
ii = np.arange(1, N - 1)             # interior points (2:N-1 in MATLAB)
s = np.concatenate(([(v[1] - v[0])/h], (v[ii + 1] - v[ii - 1])/(2*h),
                    [(v[-1] - v[-2])/h]))
error_fd = np.linalg.norm(s[ii] - vprime[ii], np.inf)
error_sp = np.linalg.norm(D @ v - vprime, np.inf)

# Plot the function and both approximations of its derivative:
xx = np.linspace(0, 2*np.pi, 300)             # fine grid for exact v'(x)
vxx = np.cos(xx)*np.exp(np.sin(xx))
fig, ax = plt.subplots(3, 1, figsize=(9, 6.5), sharex=True,
                       layout='constrained')
ax[0].plot(x, v, '.-k', markersize=9)
ax[0].set(title=r'Original function $v(x) = e^{\sin x}$', ylim=(0, 3))
ax[1].plot(xx, vxx, '-k', label="$v'(x)$")
ax[1].plot(x, s, '.r', markersize=9, label='finite differences')
ax[1].set_title(f'Finite-difference derivative: max error (interior) = '
                f'{error_fd:.2e}')
ax[2].plot(xx, vxx, '-k', label="$v'(x)$")
ax[2].plot(x, D @ v, '.b', markersize=9, label='spectral')
ax[2].set_title(f'Spectral derivative: max error = {error_sp:.2e}')
for a in ax[1:]:
    a.set_ylim(-2, 2)
    a.legend(loc='lower left')
ax[2].set_xlabel('$x$')
plt.show()
