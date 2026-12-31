from common import *
from juttner.plotting import panels, RAMP, INK, INK2
import matplotlib.pyplot as plt
D = np.load(HERE/'relax.npz'); c, t = D['c'], D['t']; V = AxisymOperator(24, 20, .25, assemble=False); at = lambda s: int(np.argmin(abs(t-s)))
g = np.sqrt(1+r*r); eq = np.exp(-(g-1)/TE); eq /= W.sum(1) @ eq
# 1. the momentum plane
pz, px = np.linspace(-4, 4, 241), np.linspace(-3, 3, 181); Z, X = np.meshgrid(pz, px); R = np.sqrt(Z*Z+X*X)+1e-12
F = lambda k: (V.ratio_at(c[k], R, Z/R)*np.exp(logw(V, R)))
fig, ax = plt.subplots(2, 3, figsize=(13, 7.2), layout='constrained', sharex=True, sharey=True); lev = np.arange(-6, .01, .5)
for a, s in zip(ax.flat, (0, .075, .25, .5, 1, 5)):
    k = at(s); v = F(k); m = a.contourf(Z, X, np.log10(np.maximum(v, 1e-12)), lev, cmap='Blues', extend='both'); a.contour(Z, X, np.log10(np.maximum(v, 1e-12)), lev[::2], colors=INK, linewidths=.4)
    a.set_title(f't = {t[k]:.3g}'); a.set_aspect('equal'); a.spines[:].set_visible(False)
for a in ax[1]: a.set_xlabel('p along the beams (mc)')
for a in ax[:, 0]: a.set_ylabel('p across (mc)')
fig.colorbar(m, ax=ax, label='log₁₀ f', shrink=.8); fig.savefig(HERE/'relax_plane.png', dpi=150); plt.close(fig)
# 2. curves
f = field(V, c); q = np.concatenate([-r[::-1], r]); fig, (a, b, d) = panels(3, 15, 4.6)
for s, col in zip((0, .075, .5, 1, 5), RAMP):
    k = at(s); a.plot(q, np.concatenate([f[k][::-1, 0], f[k][:, -1]]), color=col, lw=2, label=f't = {t[k]:.3g}')
a.plot(q, np.concatenate([eq[::-1], eq]), '--', color=INK, lw=1.2, label='exact equilibrium'); a.set(xlim=(-3.5, 3.5), xlabel='p along the beams (mc)', ylabel='f', title='(a) f along the beams, linear scale', ylim=(-.02, .92)); a.legend(frameon=False, ncol=2, loc='upper center')
v2 = r[:, None]**2/g[:, None]; Pl = np.array([(W*x*v2*mu**2).sum() for x in f]); Pt = np.array([(W*x*v2*(1-mu**2)).sum()/2 for x in f])
b.semilogx(t[1:], Pl[1:], color='#257de0', lw=2, label='along the beams'); b.semilogx(t[1:], Pt[1:], color='#f47230', lw=2, label='across'); b.axhline(TE, color=INK, ls='--', lw=1.2, label='equilibrium temperature'); b.set(xlabel='t', ylabel='pressure (density 1)', title='(b) the two pressures become equal'); b.legend(frameon=False)
E2 = eq[:, None]*np.ones(len(mu)); dist = np.array([nrm(x-E2)/nrm(E2) for x in f]); pos = np.maximum(f, 1e-300); S = np.array([(W*(x*np.log(x/E2) - x + E2)).sum() for x in pos])
d.semilogy(t, dist, color='#257de0', lw=2, label='relative L² distance'); d.semilogy(t, S, color='#f47230', lw=2, label='relative entropy'); d.set(xlim=(0, 20), xlabel='t', title='(c) distance to the exact equilibrium'); d.legend(frameon=False)
fig.savefig(HERE/'relax_curves.png', dpi=150)
k = (t >= 5) & (t <= 15); print('slopes: dist', np.polyfit(t[k], np.log(dist[k]), 1)[0], 'entropy', np.polyfit(t[k], np.log(S[k]), 1)[0]); print('entropy decreasing:', (np.diff(S) < 0).all(), np.diff(S).max(), 'end', dist[-1], S[-1], S[0]); print('Pl,Pt start', Pl[0], Pt[0], 'end', Pl[-1], Pt[-1], TE); print('most negative f/max', min(x.min()/x.max() for x in f))
