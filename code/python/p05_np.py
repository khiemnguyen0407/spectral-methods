"""p05_np.py - periodic spectral differentiation with the FFT.

NumPy version of p05.m (Chapter 3).

Repeats the spectral derivative of p04 without forming D:
    w = ifft(i k fft(v)),   k = 0, 1, ..., N/2-1, 0, -N/2+1, ..., -1
(FFT order; the entry for k = N/2 is zero because the derivative is odd).
For real v, the imaginary part of w is rounding error (keep it for complex v).
"""
import numpy as np
import matplotlib.pyplot as plt

# Differentiation of a hat function:
N = 24; h = 2*np.pi/N; x = h*np.arange(1, N + 1)
v = np.maximum(0, 1 - np.abs(x - np.pi)/2)
vhat = np.fft.fft(v)
k = np.concatenate((np.arange(0, N//2), [0], np.arange(-N//2 + 1, 0)))
what = 1j*k*vhat
w = np.real(np.fft.ifft(what))

fig, ax = plt.subplots(2, 2, figsize=(9, 5.5), layout='constrained')
xx = np.linspace(0, 2*np.pi, 481)              # fine grid for exact curves
ax[0, 0].plot(x, v, '.-', markersize=10)
ax[0, 0].set(ylim=(-0.5, 1.5), title='function: hat')
ax[0, 1].plot(xx, -np.sign(xx - np.pi)*(np.abs(xx - np.pi) < 2)/2,
              color='0.7')                     # exact derivative
ax[0, 1].plot(x, w, '.-', markersize=10)
ax[0, 1].set(ylim=(-1, 1), title='spectral derivative')

# Differentiation of exp(sin(x)):
v = np.exp(np.sin(x)); vprime = np.cos(x)*v
vhat = np.fft.fft(v)
what = 1j*k*vhat
w = np.real(np.fft.ifft(what))
error = np.linalg.norm(w - vprime, np.inf)

ax[1, 0].plot(x, v, '.-', markersize=10)
ax[1, 0].set(ylim=(0, 3), title=r'function: $e^{\sin x}$', xlabel='$x$')
ax[1, 1].plot(xx, np.cos(xx)*np.exp(np.sin(xx)), color='0.7')
ax[1, 1].plot(x, w, '.-', markersize=10)
ax[1, 1].set(ylim=(-2, 2), title='spectral derivative', xlabel='$x$')
ax[1, 1].text(2.2, 1.4, f'max error = {error:.4g}')
for a in ax.flat:
    a.grid(True)
plt.show()
