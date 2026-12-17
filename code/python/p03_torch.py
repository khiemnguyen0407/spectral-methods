"""p03_torch.py - band-limited interpolation.

PyTorch version of p03.m (Chapter 2).

Three grid functions v on the grid x_j = j*h (|x_j| <= 10) are interpolated by
their band-limited interpolants, sums of translated sinc functions,
    p(x) = sum_m v_m S_h(x - x_m),   S_h(x) = sin(pi*x/h)/(pi*x/h).
"""
import math
import torch
import matplotlib.pyplot as plt

torch.set_default_dtype(torch.float64)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

h = 1; xmax = 10
x = torch.arange(-xmax, xmax + h/2, h, device=device)            # comp. grid
xx = torch.arange(-xmax - h/20, xmax + h/10, h/10, device=device)  # plotting
titles = ['delta function', 'square wave', 'hat function']
fig, axs = plt.subplots(3, 1, figsize=(9, 6.5), layout='constrained')
for iplt, ax in enumerate(axs):          # iplt plays the role of plt in p03.m
    if iplt == 0:
        v = (x == 0).double()                      # delta function
    elif iplt == 1:
        v = (torch.abs(x) <= 3).double()           # square wave
    else:
        v = torch.clamp(1 - torch.abs(x)/3, min=0)  # hat function
    ax.plot(x.cpu(), v.cpu(), '.', color='C0', markersize=12)
    p = torch.zeros_like(xx)
    for i in range(len(x)):                        # sum of translated sincs
        p = p + v[i]*torch.sin(math.pi*(xx - x[i])/h)/(math.pi*(xx - x[i])/h)
    ax.plot(xx.cpu(), p.cpu(), 'k', linewidth=1)
    ax.axis([-xmax, xmax, -0.5, 1.5])
    ax.set_xticks(x[::2].cpu()); ax.set_yticks([0, 1])
    ax.set_title(titles[iplt], fontsize=12)
    ax.grid(True)
plt.show()
