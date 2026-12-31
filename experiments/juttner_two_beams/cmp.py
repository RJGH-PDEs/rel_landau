from common import *
from juttner.plotting import panels
D = {(th, n, L): np.load(HERE/f'r_{th:g}_{n}_{L}.npz') for th in (.2, .25) for n, L in ((8,8),(12,8),(12,12),(16,12),(16,16),(20,16),(20,20),(24,20),(32,24))}
R = D[.2, 32, 24]['f']; t = D[.2, 32, 24]['t']; rel = lambda a, b: nrm(a-b)/nrm(b)
print('t', *t); print('two references', *(f'{rel(a,b):.0e}' for a, b in zip(D[.25, 32, 24]['f'], R)))
eq = np.exp(-(np.sqrt(1+r*r)-1)/TE); eq = eq/(W.sum(1) @ eq); print('against the exact Juttner', *(f'{rel(a, eq[:,None]*np.ones(len(mu))):.0e}' for a in R)); print('|f|', *(f'{nrm(a):.3f}' for a in R))
E = {k: [rel(d['f'][0], EX)] + [rel(a, b) for a, b in zip(d['f'][1:], R[1:])] for k, d in D.items()}
for k, e in E.items(): print(k, k[1]*k[2], *(f'{v:.0e}' for v in e))
N = np.array([128*64, 256*128, 512*256]); A = np.array([9.6e-3, 2.7e-3, 5.9e-4]); one = A/nrm(R[1]); two = A/(2*nrm(R[2]))
print('Daniel et al. relative, density 1 (our t = .075):', one, ' density 2 (our t = .15):', two)
fig, (a, b) = panels(2, 13, 4.8)
a.loglog(N, one, 'o-', color='#191919', label='Daniel, Taitano, Chacón (their Fig. 12)'); a.fill_between(N, two, one, color='#191919', alpha=.15, lw=0, label='if their density is 1 per beam')
for th, c in ((.2, '#257de0'), (.25, '#00b894')):
    ks = [(th, m, m) for m in (8, 12, 16, 20)] + [(th, 24, 20)]; a.loglog([k[1]*k[2] for k in ks], [E[k][1] for k in ks], 'o-', color=c, label=f'ours, θ = {th:g}')
a.set(xlabel='unknowns', ylabel='relative L² error', title='(a) error at their t = 0.15 (our 0.075)'); a.legend(frameon=False)
i = np.argmax(mu); from juttner.plotting import RAMP, INK
for j, c in zip((0, 1, 3, 4, 5), RAMP):
    f = R[j]; q = np.concatenate([-r[::-1], r]); v = np.concatenate([f[::-1, 0], f[:, -1]]); b.semilogy(q, np.where(v > 0, v, np.nan), color=c, lw=2, label=f't = {t[j]:g}')
b.semilogy(q, np.concatenate([eq[::-1], eq]), '--', color=INK, lw=1.2, label='exact equilibrium'); b.set(xlim=(-5, 5), ylim=(1e-7, 2), xlabel='p along the beams (mc)', ylabel='f', title='(b) the relaxation, 32 × 24, our time'); b.legend(frameon=False)
fig.savefig(HERE/'two_beams.png', dpi=150)
