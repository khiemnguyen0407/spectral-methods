"""grid.py - the infinite grid hZ = {x_j = j h} for h = 1 and h = 1/2
(slide "Our infinite grid")"""
from fractions import Fraction
import matplotlib.pyplot as plt


def label(q):
    """LaTeX label of a fraction q, e.g. -3/2 -> -\\frac{3}{2}."""
    if q.denominator == 1:
        return f'${q.numerator}$'
    sign = '-' if q < 0 else ''
    return rf'${sign}\frac{{{abs(q.numerator)}}}{{{q.denominator}}}$'


fig, axs = plt.subplots(2, 1, figsize=(7.5, 2.2))
for ax, h in zip(axs, [Fraction(1), Fraction(1, 2)]):
    n = int(3/h)
    xj = [h*j for j in range(-n, n + 1)]               # grid points x_j = j h
    ax.axhline(0, color='k', lw=1)
    ax.plot([float(x) for x in xj], [0]*len(xj), 'o', color='#3a32a6', ms=6)
    for x in xj:
        ax.text(float(x), -0.5, label(x), ha='center', va='top',
                color='#c62a3d', fontsize=13)
    ax.text(-3.7, 0, '$h = $' + label(h), ha='right', va='center', fontsize=14)
    ax.set_xlim(-3.4, 3.4); ax.set_ylim(-1.7, 0.5); ax.axis('off')
plt.subplots_adjust(left=0.13, right=0.99, top=0.98, bottom=0.02, hspace=0.1)
plt.show()
