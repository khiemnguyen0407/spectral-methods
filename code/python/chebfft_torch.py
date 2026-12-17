"""chebfft_torch.py - Chebyshev differentiation via the FFT. Simple, not optimal.

PyTorch version of chebfft.m.

    w = chebfft(v)

v : values of a function at the Chebyshev points x_j = cos(j*pi/N), j = 0..N
w : values of the derivative of its Chebyshev interpolant at the same points
The data are extended evenly in theta (x = cos(theta)), differentiated with
the FFT as a periodic function of theta, and mapped back to x. For real v.
"""
import math
import torch


def chebfft(v):
    v = torch.as_tensor(v, dtype=torch.float64).flatten()
    dev = v.device
    N = len(v) - 1
    if N == 0:
        return torch.zeros(1, dtype=torch.float64, device=dev)
    x = torch.cos(torch.arange(N + 1, dtype=torch.float64, device=dev)*math.pi/N)
    ii = torch.arange(N, dtype=torch.float64, device=dev)
    V = torch.cat((v, v[1:N].flip(0)))                        # transform x -> theta
    U = torch.fft.fft(V).real
    k = torch.cat((ii, torch.zeros(1, dtype=torch.float64, device=dev),
                   torch.arange(1 - N, 0, dtype=torch.float64, device=dev)))
    W = torch.fft.ifft(1j*k*U).real
    w = torch.zeros(N + 1, dtype=torch.float64, device=dev)
    w[1:N] = -W[1:N]/torch.sqrt(1 - x[1:N]**2)                # transform theta -> x
    iu = U[:N]
    w[0] = torch.sum(ii**2*iu)/N + 0.5*N*U[N]
    w[N] = torch.sum((-1.0)**(ii + 1)*ii**2*iu)/N + 0.5*(-1.0)**(N + 1)*N*U[N]
    return w
