"""p03_np.py - band-limited interpolation.

NumPy version of p03.m (Chapter 2).

Three grid functions v on the grid x_j = j*h (|x_j| <= 10) are interpolated by
their band-limited interpolants, sums of translated sinc functions,
    p(x) = sum_m v_m S_h(x - x_m),   S_h(x) = sin(pi*x/h)/(pi*x/h).
"""
import numpy as np
import matplotlib.pyplot as plt

h = 1; xmax = 10
x = np.arange(-xmax, xmax + h/2, h)            # computational grid
xx = np.arange(-xmax - h/20, xmax + h/10, h/10)  # plotting grid (avoids x_j)
titles = ['delta function', 'square wave', 'hat function']
fig, axs = plt.subplots(3, 1, figsize=(9, 6.5), layout='constrained')
for iplt, ax in enumerate(axs):          # iplt plays the role of plt in p03.m
    if iplt == 0:
        v = (x == 0).astype(float)                 # delta function
    elif iplt == 1:
        v = (np.abs(x) <= 3).astype(float)         # square wave
    else:
        v = np.maximum(0, 1 - np.abs(x)/3)         # hat function
    ax.plot(x, v, '.', color='C0', markersize=12)
    p = np.zeros_like(xx)
    for i in range(len(x)):                        # sum of translated sincs
        p = p + v[i]*np.sin(np.pi*(xx - x[i])/h)/(np.pi*(xx - x[i])/h)
    ax.plot(xx, p, 'k', linewidth=1)
    ax.axis([-xmax, xmax, -0.5, 1.5])
    ax.set_xticks(x[::2]); ax.set_yticks([0, 1])
    ax.set_title(titles[iplt], fontsize=12)
    ax.grid(True)
plt.show()
