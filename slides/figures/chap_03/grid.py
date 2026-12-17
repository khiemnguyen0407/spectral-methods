"""grid.py - the periodic grid x_j = j*h, j = 1, ..., N, in [0, 2*pi]
(slide "Standing assumptions")"""
import numpy as np
import matplotlib.pyplot as plt

N = 12; h = 2*np.pi/N; x = h*np.arange(1, N + 1)
fig, ax = plt.subplots(figsize=(9, 1.8))
ax.plot([-0.15, 2*np.pi + 0.15], [0, 0], color='#c62a3d', lw=1.5)
ax.plot(x, 0*x, 'o', color='#c62a3d', ms=6)
ax.plot(0, 0, 'o', mfc='w', mec='#c62a3d', ms=6)       # x = 0: not stored
for j, lab in [(1, '$x_1$'), (2, '$x_2$'), (N//2, '$x_{N/2}$'),
               (N - 1, '$x_{N-1}$'), (N, '$x_N$')]:
    ax.text(x[j - 1], -0.3, lab, ha='center', va='top', fontsize=14)
for xv, lab in [(0, '$0$'), (np.pi, r'$\pi$'), (2*np.pi, r'$2\pi$')]:
    ax.text(xv, -0.85, lab, ha='center', va='top', fontsize=14, color='0.3')
ax.annotate('', xy=(x[N//2], 0.25), xytext=(x[N//2 - 1], 0.25),
            arrowprops=dict(arrowstyle='<->', lw=1))
ax.text((x[N//2] + x[N//2 - 1])/2, 0.35, '$h$', ha='center', fontsize=14)
ax.plot([x[0], x[0], x[-1], x[-1]], [0.3, 0.75, 0.75, 0.3], '--', color='0.4',
        lw=1)
ax.text((x[0] + x[-1])/2, 0.85, r'data stored: $v_1, \dots, v_N$',
        ha='center', fontsize=14, color='0.3')
ax.set(xlim=(-0.3, 2*np.pi + 0.3), ylim=(-1.4, 1.2))
ax.axis('off')
plt.show()
