"""stripping.py - how the boundary conditions strip D_N^2 of its first and last
rows and columns  (slide "Imposing the boundary conditions")"""
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

red, blue = '#c62a3d', '#3a32a6'
fig, ax = plt.subplots(figsize=(8, 3.3))
ax.set_xlim(-3.8, 7.8); ax.set_ylim(-0.35, 5.35); ax.axis('off')

def bracket(x0, x1, y0=0, y1=5):            # matrix/vector brackets
    for x, s in ((x0, 1), (x1, -1)):
        ax.plot([x + 0.15*s, x, x, x + 0.15*s], [y0, y0, y1, y1], 'k', lw=1.5)

# Matrix D_N^2 with its hatched first/last rows and columns
for (x, y, w, h) in [(0, 4.4, 5, 0.6), (0, 0, 5, 0.6), (0, 0, 0.6, 5), (4.4, 0, 0.6, 5)]:
    ax.add_patch(Rectangle((x, y), w, h, fill=False, hatch='////', ec=red, lw=0))
ax.add_patch(Rectangle((0.6, 0.6), 3.8, 3.8, fill=False, ec=blue, ls='--', lw=1.2))
bracket(0, 5)
ax.text(2.5, 2.5, r'$\widetilde{D}_N^{\,2}$', color=blue, fontsize=22, ha='center',
        va='center')
ax.text(2.5, 1.2, r'$(N-1)\times(N-1)$', color=blue, fontsize=12, ha='center')

# Vectors w (left) and v (right)
rows = [4.7, 3.9, 2.5, 1.1, 0.3]
for X, name, note in [(-1.3, 'w', 'ignored'), (6.1, 'v', 'zeroed')]:
    bracket(X - 0.6, X + 0.6)
    for y, lab in zip(rows, ['0', '1', None, 'N-1', 'N']):
        txt = r'$\vdots$' if lab is None else rf'${name}_{{{lab}}}$'
        ax.text(X, y, txt, ha='center', va='center', fontsize=14,
                color=red if lab in ('0', 'N') else 'k')
    for y in (rows[0], rows[-1]):
        dx = -1 if name == 'w' else 1
        ax.annotate(note, xy=(X + 0.55*dx, y), xytext=(X + 1.4*dx, y), color=red,
                    fontsize=13, va='center', ha='right' if dx < 0 else 'left',
                    arrowprops=dict(arrowstyle='->', color=red))
ax.text(-0.25, 2.5, '$=$', fontsize=18, ha='center', va='center')
plt.show()
