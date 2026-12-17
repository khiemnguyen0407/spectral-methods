"""p05_torch.py - periodic spectral differentiation with the FFT.

PyTorch version of p05.m (Chapter 3).

Repeats the spectral derivative of p04 without forming D:
    w = ifft(i k fft(v)),   k = 0, 1, ..., N/2-1, 0, -N/2+1, ..., -1
(FFT order; the entry for k = N/2 is zero because the derivative is odd).
For real v, the imaginary part of w is rounding error (keep it for complex v).
"""
import math
import torch
import matplotlib.pyplot as plt

torch.set_default_dtype(torch.float64)        # spectral accuracy needs float64
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Differentiation of a hat function:
N = 24; h = 2*math.pi/N; x = h*torch.arange(1, N + 1, device=device)
v = torch.clamp(1 - torch.abs(x - math.pi)/2, min=0)
vhat = torch.fft.fft(v)
k = torch.cat((torch.arange(0, N//2), torch.zeros(1),
               torch.arange(-N//2 + 1, 0))).to(device)
what = 1j*k*vhat
w = torch.fft.ifft(what).real

fig, ax = plt.subplots(2, 2, figsize=(9, 5.5), layout='constrained')
xx = torch.linspace(0, 2*math.pi, 481)        # fine grid for exact curves
ax[0, 0].plot(x.cpu(), v.cpu(), '.-', markersize=10)
ax[0, 0].set(ylim=(-0.5, 1.5), title='function: hat')
ax[0, 1].plot(xx, -torch.sign(xx - math.pi)*(torch.abs(xx - math.pi) < 2)/2,
              color='0.7')                    # exact derivative
ax[0, 1].plot(x.cpu(), w.cpu(), '.-', markersize=10)
ax[0, 1].set(ylim=(-1, 1), title='spectral derivative')

# Differentiation of exp(sin(x)):
v = torch.exp(torch.sin(x)); vprime = torch.cos(x)*v
vhat = torch.fft.fft(v)
what = 1j*k*vhat
w = torch.fft.ifft(what).real
error = torch.linalg.norm(w - vprime, math.inf).item()

ax[1, 0].plot(x.cpu(), v.cpu(), '.-', markersize=10)
ax[1, 0].set(ylim=(0, 3), title=r'function: $e^{\sin x}$', xlabel='$x$')
ax[1, 1].plot(xx, torch.cos(xx)*torch.exp(torch.sin(xx)), color='0.7')
ax[1, 1].plot(x.cpu(), w.cpu(), '.-', markersize=10)
ax[1, 1].set(ylim=(-2, 2), title='spectral derivative', xlabel='$x$')
ax[1, 1].text(2.2, 1.4, f'max error = {error:.4g}')
for a in ax.flat:
    a.grid(True)
plt.show()
