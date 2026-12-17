"""p04_torch.py - periodic spectral differentiation with a matrix.

PyTorch version of p04.m (Chapter 3).

On the grid x_j = j*h, h = 2*pi/N, the spectral differentiation matrix D is
circulant with first column c_0 = 0, c_j = (1/2) (-1)^j cot(j h/2).  With
N = 24 points, D differentiates v(x) = exp(sin(x)) almost to machine
precision, while centred finite differences are only accurate to O(h^2).
"""
import math
import torch
import matplotlib.pyplot as plt

torch.set_default_dtype(torch.float64)        # spectral accuracy needs float64
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def circulant(c):
    """Circulant matrix with first column c: C[i, j] = c[(i - j) mod N]."""
    i = torch.arange(len(c), device=c.device)
    return c[(i[:, None] - i[None, :]) % len(c)]


# Set up grid and differentiation matrix:
N = 24; h = 2*math.pi/N; x = h*torch.arange(1, N + 1, device=device)
j_vector = torch.arange(1, N, device=device)
column = torch.cat((torch.zeros(1, device=device),
                    0.5*(-1.0)**j_vector/torch.tan(j_vector*h/2)))
D = circulant(column)                # = toeplitz(column, row) in p04.m

# Differentiation of exp(sin(x)):
v = torch.exp(torch.sin(x))
vprime = torch.cos(x)*v

# Finite differences: centred inside, one-sided at the two ends:
ii = torch.arange(1, N - 1, device=device)   # interior points (2:N-1)
s = torch.cat((((v[1] - v[0])/h).reshape(1), (v[ii + 1] - v[ii - 1])/(2*h),
               ((v[-1] - v[-2])/h).reshape(1)))
error_fd = torch.linalg.norm(s[ii] - vprime[ii], math.inf).item()
error_sp = torch.linalg.norm(D @ v - vprime, math.inf).item()

# Plot the function and both approximations of its derivative:
x, v, s, Dv = (a.cpu() for a in (x, v, s, D @ v))
xx = torch.linspace(0, 2*math.pi, 300)        # fine grid for exact v'(x)
vxx = torch.cos(xx)*torch.exp(torch.sin(xx))
fig, ax = plt.subplots(3, 1, figsize=(9, 6.5), sharex=True,
                       layout='constrained')
ax[0].plot(x, v, '.-k', markersize=9)
ax[0].set(title=r'Original function $v(x) = e^{\sin x}$', ylim=(0, 3))
ax[1].plot(xx, vxx, '-k', label="$v'(x)$")
ax[1].plot(x, s, '.r', markersize=9, label='finite differences')
ax[1].set_title(f'Finite-difference derivative: max error (interior) = '
                f'{error_fd:.2e}')
ax[2].plot(xx, vxx, '-k', label="$v'(x)$")
ax[2].plot(x, Dv, '.b', markersize=9, label='spectral')
ax[2].set_title(f'Spectral derivative: max error = {error_sp:.2e}')
for a in ax[1:]:
    a.set_ylim(-2, 2)
    a.legend(loc='lower left')
ax[2].set_xlabel('$x$')
plt.show()
