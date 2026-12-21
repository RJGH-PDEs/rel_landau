"""One picture of a beam run (run.py, its largest size): f relaxing, the conservation laws, and the relative entropy.

H[f | J_eq] with J_eq the drifting Juttner with the invariants of f. Since log(J_eq / w) is a combination of 1, gamma and p_z, which are
conserved, H[f | J_eq] = H[f | w] - H[J_eq | w]: it decreases as H[f | w] does, and tends to 0.
Run: python3 summary.py [mild|separated]   (a few seconds; needs <case>.npz from run.py)   ->  <case>_summary.png"""
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parents[1])); sys.path.insert(0, str(HERE))
from juttner.axisym import AxisymOperator
from juttner.plotting import AQUA, BLUE, GRID, INK, INK2, VIOLET, plt, save
from run import BEAMS, CASE, NAME, SIZES, THETA, equilibrium, invariants, log_juttner

n, L = SIZES[-1]


def relative_entropy(X, f, log_ref):
    """int f ln(f / J) - f + J for f[..., k, l] against J = exp(log_ref(r, mu)), on the grid; where f <= 0 the integrand is left out."""
    G = X.grid; r = X.energy.r(G.x)
    logw = -(np.sqrt(1 + r * r) - 1) / X.theta - np.log(X.Z)
    lj = log_ref(r[:, None], G.mu[None]) - logw[:, None]                   # log(J / w)
    with np.errstate(divide='ignore'):
        keep = np.log(G.m)[:, None] + lj > -700                             # elsewhere the weight m J / w is 0 in double
    d = np.where(keep, G.ratio(f) * np.exp(-np.where(keep, lj, 0)), 1) - 1  # f / J - 1
    pos = d > -1
    with np.errstate(all='ignore'):
        phi = np.where(abs(d) < 1e-3, d * d * (1 / 2 - d * (1 / 6 - d * (1 / 12 - d / 20))), (1 + d) * np.log1p(np.where(pos, d, 0)) - d)
        return (np.where(pos, phi, 0) * G.weighted(lj) * G.wmu / 2).sum((-2, -1))


def main():
    data = np.load(HERE / f'{CASE}.npz'); t, f, feq = data['t'], data['f'], data['feq']
    X = AxisymOperator(n, L, THETA, assemble=False)
    Ueq, teq = equilibrium(BEAMS); exact = invariants(BEAMS)
    M = X.moments(f)
    H = relative_entropy(X, f, lambda r, mu: log_juttner(r, mu, Ueq, teq))
    print(f'H[f | J_eq] from {H[0]:.4f} to {H[-1]:.1e}; increases: {int((np.diff(H) > 0).sum())}; '
          f'H[f | w] - H[J_eq | w] at t = 0: {data["H"][0] - data["H"][-1]:.4f}')

    w = lambda r: np.exp(-(np.sqrt(1 + r * r) - 1) / THETA) / X.Z
    px, pz = np.meshgrid(np.linspace(-3, 3, 241), np.linspace(-3, 3.6, 265)); r = np.hypot(px, pz); mu = np.where(r > 0, pz / np.maximum(r, 1e-300), 1)
    shots = (0, .5, 2, 8)
    vals = [w(r) * X.ratio_at(f[abs(t - s).argmin()], r, mu) for s in shots] + [np.exp(log_juttner(r, mu, Ueq, teq))]
    levels = np.linspace(0, max(v.max() for v in vals), 21)

    fig = plt.figure(figsize=(13, 7.4), layout='constrained')
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.05])
    ax = top.subplots(1, 5, sharey=True)
    for A, v, title in zip(ax, vals, [f'$t = {s:g}$' for s in shots] + [NAME(Ueq) + r' $J_{\rm eq}$']):
        A.contourf(px, pz, v, levels=levels, cmap='Blues'); A.contour(px, pz, v, levels=levels[1::2], colors=INK2, linewidths=.3)
        A.set_aspect('equal'); A.set_title(title); A.set_xlabel('$p_x$')
        for s in ('top', 'right'):
            A.spines[s].set_visible(False)
    ax[0].set_ylabel('$p_z$')
    (a, u, tb), (a2, _, _) = BEAMS
    top.suptitle(f'(a) two beams ({a:g} along $+z$, {a2:g} along $-z$; four-velocity {u:g}, θ = {tb:g}) relax to the ' + NAME(Ueq) + ' '
                 f'with their mass, momentum and energy ($U$ = {Ueq:.3f}, θ = {teq:.3f})', x=.01, ha='left', fontsize=11)

    B, C = bottom.subplots(1, 2)
    for A in (B, C):
        A.grid(color=GRID, lw=.8); A.set_axisbelow(True)
    for m, ex, name, col, ls in zip(M, exact, ('mass', 'momentum $p_z$', 'energy'), (BLUE, AQUA, VIOLET), ('-', '--', ':')):
        err = abs(m - ex) / (abs(ex) or 1)                                  # absolute where the exact value is 0 (momentum, symmetric beams)
        B.semilogy(t, np.maximum(err, 1e-18), color=col, lw=2, ls=ls, label=f'{name}: {err.max():.0e}, ' + ('constant in time' if np.all(m == m[0]) else f'changes by {abs(m - m[0]).max():.0e}'))
    B.set_ylim(1e-17, 1); B.set_xlabel('$t$')
    B.axhspan(1e-17, 1e-13, color=GRID, alpha=.5, lw=0); B.text(1, 3e-15, 'rounding', color=INK2, fontsize=8)
    B.set_title('(b) conservation: |value − exact| / |exact|' + (' (momentum: absolute, exact = 0)' if not exact[1] else '')); B.legend(frameon=False, loc='upper right', fontsize=9)
    C.semilogy(t, H, color=BLUE, lw=2)
    C.set_xlabel('$t$'); C.set_title(r'(c) relative entropy $H[f\,|\,J_{\rm eq}]$')
    C.text(.97, .93, f'K+1 = {n}, L = {L} ({n * L} functions)\nbasis: Jüttner at θ = {THETA:.4g}; m = c = 1', transform=C.transAxes,
           ha='right', va='top', color=INK2, fontsize=9)
    save(fig, HERE / f'{CASE}_summary.png')


if __name__ == '__main__':
    main()
