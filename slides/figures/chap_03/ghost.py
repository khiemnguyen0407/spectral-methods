"""ghost.py - periodic boundary condition for centred differences: the ghost
values are v_0 = v_N and v_{N+1} = v_1 (slide "Scheme (B)")"""
import numpy as np
import matplotlib.pyplot as plt

N = 10; j = np.arange(1, N + 1)
fig, ax = plt.subplots(figsize=(9, 2.1))
ax.plot([0, N + 1], [0, 0], ':', color='0.5', lw=1.5)
ax.plot([1, N], [0, 0], color='#3a32a6', lw=1.5)
ax.plot(j, 0*j, 'o', color='#3a32a6', ms=7)
ax.plot([0, N + 1], [0, 0], 'o', mfc='w', mec='#c62a3d', mew=1.5, ms=8)
labels = {0: '$x_0$', 1: '$x_1$', 2: '$x_2$', N - 1: '$x_{N-1}$', N: '$x_N$',
          N + 1: '$x_{N+1}$'}
for jj, lab in labels.items():
    ax.text(jj, -0.25, lab, ha='center', va='top', fontsize=14)
arrow = dict(arrowstyle='->', color='#c62a3d', lw=1.3)
ax.annotate('', xy=(0, 0.12), xytext=(N, 0.12),
            arrowprops=dict(arrow, connectionstyle='arc3,rad=0.12'))
ax.annotate('', xy=(N + 1, -0.75), xytext=(1, -0.75),
            arrowprops=dict(arrow, connectionstyle='arc3,rad=0.08'))
ax.text(N/2, 0.95, '$v_0 = v_N$', ha='center', fontsize=14, color='#c62a3d')
ax.text(N/2 + 0.5, -1.65, '$v_{N+1} = v_1$', ha='center', fontsize=14,
        color='#c62a3d')
ax.set(xlim=(-0.6, N + 1.6), ylim=(-1.8, 1.3))
ax.axis('off')
plt.show()
