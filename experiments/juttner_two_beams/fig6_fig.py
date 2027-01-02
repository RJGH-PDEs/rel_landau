"""From fig6_64_24_0.6.npz: fig6.png (three decades below the peak), fig6_full.png (the scale of the published figure, to 1e-10), and the errors; then the size of the rays at t = 0 for other sizes."""
import os; os.environ['BEAMS'] = 'fig6'
from common import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
D = np.load(HERE/'fig6_64_24_0.6.npz'); t = D['t']; V = AxisymOperator(64, 24, .6, assemble=False); c = np.zeros((len(t), 64, 24)); c[:, :, ::2] = D['y']
pz, px = np.linspace(-12, 12, 481), np.linspace(0, 12, 241); Z, X = np.meshgrid(pz, px); R = np.sqrt(Z*Z+X*X)+1e-12
F = lambda V, c: np.stack([V.ratio_at(c, a, z/a) for a, z in zip(R, Z)])*np.exp(logw(V, R))
k = [int(np.argmin(abs(t-s))) for s in (0, .5, 275)]; v = [F(V, c[j]) for j in k]; ex0 = np.exp(logf(R, Z/R)); exE = np.exp(-(np.sqrt(1+R*R)-1)/TE)/(4*np.pi*TE*kve(2, 1/TE)); pk = ex0.max()
for full in (0, 1):
    fig, ax = plt.subplots(3, 1, figsize=(7, 10), layout='constrained', sharex=True)
    for a, j, f in zip(ax, k, v):
        m = a.imshow(np.log10(np.maximum(f if full else f/f.max(), 1e-30)), origin='lower', extent=(-12, 12, 0, 12), cmap='jet', vmin=-10 if full else -3, vmax=np.log10(f.max()) if full else 0, interpolation='bilinear')
        fig.colorbar(m, ax=a, label='log₁₀ f' if full else 'log₁₀ (f / peak)', shrink=.9); a.set_ylabel('p across (mc)'); a.set_title(f't = {t[j]:g}  (theirs: {2*t[j]:g})')
    ax[-1].set_xlabel('p along the beams (mc)'); fig.savefig(HERE/('fig6_full.png' if full else 'fig6.png'), dpi=110); plt.close(fig)
print(f'peak of log10 f: exact {np.log10(pk):.3f} at t = 0, {np.log10(exE.max()):.3f} at the end; ours {np.log10(v[0].max()):.3f}, {np.log10(v[2].max()):.3f}')
q = exE > 1e-8; print(f'end, where f > 1e-8: largest relative error {abs(v[2][q]/exE[q]-1).max():.0e}'); q = ex0 > 1e-3; print(f't = 0, where f > 1e-3: largest |log10 ratio| {abs(np.log10(v[0][q]/ex0[q])).max():.2f}')
print('rays: largest |f| / peak at t = 0 where the exact f < 1e-10, and largest error / peak')
for th in (.5, .6):
    V = AxisymOperator(64, 32, th, assemble=False); c = project(V)
    for n in (48, 64):
        for L in (16, 24, 32): d = c.copy(); d[n:] = 0; d[:, L:] = 0; f = F(V, d); print(f'  theta {th} {n} x {L}: {abs(f[ex0 < 1e-10]).max()/pk:.0e}  {abs(f-ex0).max()/pk:.0e}', flush=True)
