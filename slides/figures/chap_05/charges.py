"""charges.py - the potential at z due to three charges z_1, z_2, z_3, each
of strength 1/3  (slide "The potential of N point charges")"""
import matplotlib.pyplot as plt

zk = [(-1.25, 1.0), (0.45, 1.25), (1.9, 0.12)]
labels = [(r'$\frac{1}{3}\log|z - z_1|$', (-1.05, 0.38)),
          (r'$\frac{1}{3}\log|z - z_2|$', (0.95, 0.80)),
          (r'$\frac{1}{3}\log|z - z_3|$', (1.05, -0.17))]

fig, ax = plt.subplots(figsize=(5.2, 3.0))
for k, ((a, b), (lab, pos)) in enumerate(zip(zk, labels)):
    ax.annotate('', xy=(0, 0), xytext=(a, b),
                arrowprops=dict(arrowstyle='->', ls='--', color='#3a32a6', lw=1.5,
                                shrinkA=4, shrinkB=4))
    ax.plot(a, b, 'o', color='#c62a3d', ms=7)
    ax.text(a + 0.08, b + 0.08, f'$z_{k + 1}$', color='#c62a3d', fontsize=15)
    ax.text(*pos, lab, color='#3a32a6', fontsize=13, ha='center', va='center')
ax.plot(0, 0, 'ko', ms=6)
ax.text(-0.1, -0.12, '$z$', fontsize=15, ha='right')
ax.set_aspect('equal')
ax.axis('off')
ax.set_xlim(-2.2, 2.6)
ax.set_ylim(-0.35, 1.5)
plt.tight_layout()
plt.show()
