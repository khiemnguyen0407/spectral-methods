"""unit_circle.py - the three variables of the chapter: z = exp(i theta) on the
unit circle, its reciprocal 1/z = conj(z), and x = Re z = cos(theta)
(slide "Three variables: z, theta and x")"""
import numpy as np
import matplotlib.pyplot as plt

blue, red = '#3a32a6', '#c62a3d'
th = 1.0                                           # the angle theta
z = np.exp(1j*th)
s = np.linspace(0, 2*np.pi, 300)
fig, ax = plt.subplots(figsize=(4.6, 4.4))
ax.plot(np.cos(s), np.sin(s), color='0.7', lw=2)
ax.plot([-1.25, 1.25], [0, 0], color=blue, lw=1)
ax.plot([0, z.real], [0, z.imag], color=blue, lw=2)
ax.plot([0, z.real], [0, -z.imag], '--', color=blue, lw=1.5)
ax.plot([z.real, z.real], [z.imag, -z.imag], '--', color=red, lw=1.5)
a = np.linspace(0, th, 50)
ax.plot(0.25*np.cos(a), 0.25*np.sin(a), color=blue)
ax.plot(0.25*np.cos(a), -0.25*np.sin(a), color=blue)
ax.plot([z.real, z.real, z.real], [z.imag, 0, -z.imag], 'o', color='k', ms=6)
ax.text(z.real + 0.04, z.imag + 0.06, r'$z = e^{i\theta}$', fontsize=15)
ax.text(z.real + 0.04, -z.imag - 0.17, r'$z^{-1} = \bar z = e^{-i\theta}$',
        fontsize=15)
ax.text(0.28, 0.1, r'$\theta$', fontsize=15, color=blue)
ax.text(0.28, -0.2, r'$-\theta$', fontsize=15, color=blue)
ax.annotate(r'$x = \mathrm{Re}\,z = \cos\theta$', xy=(z.real, 0),
            xytext=(0.62, -0.45), fontsize=15, color=red,
            arrowprops=dict(arrowstyle='->', color=red))
ax.text(-1.2, 0.06, '$-1$', fontsize=14); ax.text(1.02, 0.06, '$1$', fontsize=14)
ax.set_aspect('equal'); ax.axis('off')
ax.set(xlim=(-1.3, 1.9), ylim=(-1.2, 1.15))
plt.tight_layout()
plt.show()
