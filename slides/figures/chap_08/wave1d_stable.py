"""wave1d_stable.py - Program 19 with the stable time step dt = 8/N^2
(Trefethen's choice) and a longer run, 0 <= t <= 4: the pulse travels to
the left, reflects with a change of sign at x = -1, then at x = 1
(slide "With a stable time step")"""
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from chebfft_np import chebfft

N = 128; x = np.cos(np.pi*np.arange(N + 1)/N); dt = 8/N**2
v = np.exp(-200*x**2); vold = np.exp(-200*(x - dt)**2)
tmax = 4; tplot = 0.075
plotgap = round(tplot/dt); dt = tplot/plotgap; nplots = round(tmax/tplot)
plotdata = [v]; tdata = [0.0]
for i in range(1, nplots + 1):
    for n in range(plotgap):
        w = chebfft(chebfft(v)); w[0] = 0; w[N] = 0
        vnew = 2*v - vold + dt**2*w; vold = v; v = vnew
    plotdata.append(v); tdata.append(dt*i*plotgap)
plotdata = np.array(plotdata); tdata = np.array(tdata)

# Same layout as Output 19.  Waterfall with white "curtains" (hidden lines
# removed), and max|v| at the plotting times:
fig = plt.figure(figsize=(10, 5), layout='constrained')
gs = fig.add_gridspec(1, 2, width_ratios=[1.6, 1])
ax = fig.add_subplot(gs[0], projection='3d')
xs = np.r_[x[0], x, x[-1]]
verts = [np.column_stack([xs, np.full(N + 3, t), np.r_[-2, u, -2]])
         for t, u in zip(tdata, plotdata)]
ax.add_collection3d(Poly3DCollection(verts[::-1], facecolors='w',
                                     edgecolors='k', linewidths=0.6))
ax.set(xlim=(-1, 1), ylim=(0, tmax), zlim=(-2, 2), xticks=[-1, 0, 1],
       zticks=[-2, 0, 2], xlabel='$x$', ylabel='$t$', title='$u(x, t)$')
ax.view_init(elev=40, azim=-60); ax.grid(False)
ax.set_box_aspect((1.3, 1.6, 0.7), zoom=1.15)
ax2 = fig.add_subplot(gs[1])
ax2.plot(tdata, np.max(abs(plotdata), axis=1), 'k.-')
ax2.set(xlabel='$t$', ylim=(0, 1.5), title=r'$\max_j |v_j(t)|$')
ax2.grid(True)
plt.show()
