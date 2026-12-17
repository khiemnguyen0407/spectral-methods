"""ex82_np.py - timing study: cheb (matrix-vector product) versus chebfft.

NumPy version of ex82.m (Chapter 8 exercises).

Exercise 8.2. Study the relative efficiencies of cheb and chebfft as a function
of N. Do not count the time taken by cheb to form the differentiation matrix
D_N, just the time taken to multiply D_N by a vector. The product D_N u costs
O(N^2) operations, chebfft O(N log N). Test function u(x) = exp(x) sin(5x),
N = 2^8, ..., 2^13.
"""
import sys
from pathlib import Path
import time
import numpy as np
import matplotlib.pyplot as plt
# The shared helpers (cheb, chebfft) live in code/python:
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'code' / 'python'))
from cheb_np import cheb
from chebfft_np import chebfft


def timing(f, nrep=10):
    """Shortest wall-clock time of nrep calls of f(), after one warm-up call
    (a single tic/toc, as in ex82.m, is too noisy for such short times)."""
    f()
    times = []
    for _ in range(nrep):
        tstart = time.perf_counter()
        f()
        times.append(time.perf_counter() - tstart)
    return min(times)


Nvec = 2**np.arange(8, 14)
tlist = np.zeros((len(Nvec), 2))
diff = np.zeros(len(Nvec))          # max |D u - chebfft(u)|
tic = time.perf_counter()
for i, N in enumerate(Nvec):
    D, x = cheb(N)
    u = np.exp(x)*np.sin(5*x)

    # Measure the time of computation by using the differentiation matrix.
    tlist[i, 0] = timing(lambda: D @ u)
    # Measure the time of computation by using chebfft.
    tlist[i, 1] = timing(lambda: chebfft(u))

    uprime1 = D @ u
    uprime2 = chebfft(u)
    diff[i] = np.max(np.abs(uprime1 - uprime2))
print(f'total time {time.perf_counter() - tic:.1f} s')
print('     N    D*u [s]    chebfft [s]   max|D*u - chebfft(u)|')
for N, (t1, t2), d in zip(Nvec, tlist, diff):
    print(f'{N:6d}  {t1:9.2e}  {t2:12.2e}  {d:14.2e}')

# Plot the timings against N, with the slopes N^2 and N log N for reference:
fig, ax = plt.subplots(figsize=(9, 5), layout='constrained')
ax.loglog(Nvec, tlist[:, 0], 'o-', color='C0', label=r'$D_N u$ (cheb)')
ax.loglog(Nvec, tlist[:, 1], 's-', color='C3', label='chebfft$(u)$')
ax.loglog(Nvec, tlist[-1, 0]*(Nvec/Nvec[-1])**2, '--', color='C0',
          label=r'$\propto N^2$')
ax.loglog(Nvec, tlist[-1, 1]*Nvec*np.log(Nvec)/(Nvec[-1]*np.log(Nvec[-1])),
          '--', color='C3', label=r'$\propto N \log N$')
ax.set(xlabel='$N$', ylabel='time [s]', xticks=Nvec, xticklabels=Nvec,
       title=r"Time to compute $u'$ at the Chebyshev points (NumPy)")
ax.xaxis.set_minor_locator(plt.NullLocator())
ax.legend()
ax.grid(True, which='major')
plt.show()
