"""chebfft_np.py - Chebyshev differentiation via the FFT. Simple, not optimal.

NumPy version of chebfft.m.

    w = chebfft(v)

v : values of a function at the Chebyshev points x_j = cos(j*pi/N), j = 0..N
w : values of the derivative of its Chebyshev interpolant at the same points
The data are extended evenly in theta (x = cos(theta)), differentiated with
the FFT as a periodic function of theta, and mapped back to x. For real v.
"""
import numpy as np


def chebfft(v):
    v = np.asarray(v, dtype=float).ravel()
    N = len(v) - 1
    if N == 0:
        return np.zeros(1)
    x = np.cos(np.arange(N + 1)*np.pi/N)
    ii = np.arange(N)
    V = np.concatenate((v, v[N - 1:0:-1]))                    # transform x -> theta
    U = np.fft.fft(V).real
    k = np.concatenate((ii, [0], np.arange(1 - N, 0)))        # wavenumbers
    W = np.fft.ifft(1j*k*U).real
    w = np.zeros(N + 1)
    w[1:N] = -W[1:N]/np.sqrt(1 - x[1:N]**2)                   # transform theta -> x
    w[0] = np.sum(ii**2*U[ii])/N + 0.5*N*U[N]
    w[N] = np.sum((-1.0)**(ii + 1)*ii**2*U[ii])/N + 0.5*(-1.0)**(N + 1)*N*U[N]
    return w
