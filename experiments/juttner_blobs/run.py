"""Four Jüttner blobs relax under the relativistic Landau operator: general 3D data, all m (juttner/full.py). Units m = c = 1.

Initial data: f0 = sum_j a_j J(U_j), J(U) the Jüttner at temperature 0.4 drifting with four-velocity U (lab mass 1), U_j = 0.8 c_j,
c_j the unit vectors towards the corners (1,1,1), (1,-1,-1), (-1,1,-1), (-1,-1,1) of a tetrahedron: a relativistic version of the four blobs of Pennie and Gamba
(2019), as in the Coulomb paper. The end state is the Jüttner with the mass, momentum and energy of f0 (closed form, Bessel functions).
  equal:   a_j = 1/4: no momentum; the end state is the Jüttner at rest, and the basis is centred on it (theta = theta_eq): the end
           state is the weight itself.
  sharp:   as equal with four-velocity 1.2, temperature 0.25: the four peaks are visible, but resolved only to 3e-2 (for the picture).
  sharp_large: the same data at K+1 = L+1 = 24, 28, 32 (up to 32768 functions), to see it converge.
  unequal: a_j = 0.4, 0.3, 0.2, 0.1: momentum in an oblique direction; the end state drifts. Basis theta = theta_eq of that Jüttner.

Run: python3 run.py [equal|unequal|sharp]   (a few minutes on 10 cores)  ->  <case>.npz, <case>.png, and the checks printed."""
import sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from scipy.special import kve
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parents[1]))
from juttner.diagnostics import entropy
from juttner.evolve import evolve
from juttner.full import FullOperator
from juttner.plotting import AQUA, BLUE, GRID, INK, INK2, VIOLET, YELLOW, plt, save

CORNERS = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3)
#        weights                  four-velocity, temperature  sizes (K + 1, L + 1)
CASES = {'equal':   ((.25, .25, .25, .25), .8, .4,  ((10, 10), (12, 12))),     # 1000 and 1728 functions; f0 resolved to 5e-3
         'unequal': ((.4, .3, .2, .1),     .8, .4,  ((10, 10), (12, 12))),
         'sharp':   ((.25, .25, .25, .25), 1.2, .25, ((16, 16), (20, 20))),    # four visible peaks; f0 resolved to 3e-2 (a picture)
         'sharp_large': ((.25, .25, .25, .25), 1.2, .25, ((24, 24), (28, 28), (32, 32)))}   # the same, larger (block storage, layers)
CASE = sys.argv[1] if len(sys.argv) > 1 else 'equal'
WEIGHTS, U_BLOB, THETA_BLOB, SIZES = CASES[CASE]
BLOBS = [(a, U_BLOB * c, THETA_BLOB) for a, c in zip(WEIGHTS, CORNERS)]
TIMES = np.unique(np.r_[0, np.geomspace(.01, 100, 100), .5, 2, 8])

h = lambda th: kve(3, 1 / th) / kve(2, 1 / th)                          # enthalpy per particle, m = 1


def log_juttner(p, U, th):
    """Jüttner with lab mass 1 at temperature th drifting with four-velocity U (3-vector), at points p [..., 3]."""
    U = np.asarray(U, float); U0 = np.sqrt(1 + U @ U)
    return -(U0 * np.sqrt(1 + (p * p).sum(-1)) - p @ U - 1) / th - np.log(U0 * 4 * np.pi * th * kve(2, 1 / th))


def invariants(blobs):
    """Mass, momentum (3-vector) and energy of sum a J(U, th): N^0 = n U0, T^{0i} = n h U0 U^i, T^{00} = n h U0^2 - n th, n U0 = a."""
    U0 = lambda U: np.sqrt(1 + U @ U)
    return (sum(a for a, U, t in blobs), sum(a * h(t) * U for a, U, t in blobs),
            sum(a * (h(t) * U0(U) - t / U0(U)) for a, U, t in blobs))


def equilibrium(blobs):
    """(U 3-vector, theta) of the Jüttner with the invariants of the blobs (mass 1): h U = P, h U0 - theta / U0 = E."""
    _, P, E = invariants(blobs); Pn = np.linalg.norm(P)
    U_of = lambda th: brentq(lambda U: h(th) * U - Pn, 0, 50) if Pn else 0.
    th = brentq(lambda th: h(th) * np.sqrt(1 + U_of(th)**2) - th / np.sqrt(1 + U_of(th)**2) - E, 1e-3, 50)
    return (U_of(th) * P / Pn if Pn else np.zeros(3)), th


def relative_entropy(X, f, log_ref):
    """int f ln(f / J) - f + J on the 3D grid, J = exp(log_ref(p)); where f <= 0 the integrand is left out."""
    G = X.grid; P = G.points()
    lj = log_ref(P) - (-(np.sqrt(1 + (P * P).sum(-1)) - 1) / X.theta - np.log(X.axi.Z))        # log(J / w)
    with np.errstate(divide='ignore'):
        keep = np.log(G.m)[:, None] + lj > -700
    d = np.where(keep, G.ratio(f) * np.exp(-np.where(keep, lj, 0)), 1) - 1
    pos = d > -1
    with np.errstate(all='ignore'):
        phi = np.where(abs(d) < 1e-3, d * d * (1 / 2 - d * (1 / 6 - d * (1 / 12 - d / 20))), (1 + d) * np.log1p(np.where(pos, d, 0)) - d)
        return (np.where(pos, phi, 0) * G.weighted(lj) * G.wa).sum((-2, -1))


def main():
    Ueq, teq = equilibrium(BLOBS); exact = invariants(BLOBS)
    print(f'{CASE} blobs: mass {exact[0]:.6f}, momentum {np.round(exact[1], 6)}, energy {exact[2]:.6f}; end state: Jüttner, U = {np.round(Ueq, 5)}, '
          f'theta = {teq:.5f} (the basis temperature)')
    log_eq = lambda p: log_juttner(p, Ueq, teq)
    runs = {}
    for n, L in SIZES:
        s = time.time(); X = FullOperator(n, L, teq); build = time.time() - s
        logw = lambda p: -(np.sqrt(1 + (p * p).sum(-1)) - 1) / teq - np.log(X.axi.Z)
        log_f0 = lambda p: np.logaddexp.reduce([np.log(a) + log_juttner(p, U, t) for a, U, t in BLOBS], 0) - logw(p)
        G = X.grid; f0 = G.project(log_f0); feq = G.project(lambda p: log_eq(p) - logw(p))
        trunc = np.sqrt(max(0, 1 - (f0**2).sum() / (G.weighted(2 * log_f0(G.points())) * G.wa).sum()))
        s = time.time(); g = evolve(X, f0, TIMES, scheme='etd'); run = time.time() - s
        f = g.copy(); f[:, 0, 0] += 1
        M, P, E = X.moments(f); H = np.array([relative_entropy(X, u, log_eq) for u in f]); negative = np.array([entropy(G, u)[1] for u in g])
        dist = np.sqrt(((f - feq)**2).sum((1, 2)) / (feq**2).sum())
        runs[n, L] = (X if (n, L) == SIZES[-1] else None), f, H, dist
        print(f'K+1 = {n}, L+1 = {L} ({n * L * L} functions): tensor {build:.0f} s, run {run:.0f} s; f0 resolved to {trunc:.0e}; '
              f'Q(J, J) {abs(X(np.pad([[1.]], ((0, n - 1), (0, L * L - 1))))).max():.0e}; invariant rows before set to 0: {X.residual:.0e}')
        print(f'   moments at t = 0 vs exact: mass {M[0] - exact[0]:.0e}, momentum {abs(P[0] - exact[1]).max():.0e}, energy {E[0] - exact[2]:.0e}; '
              f'change over the run: {abs(M - M[0]).max():.0e}, {abs(P - P[0]).max():.0e}, {abs(E - E[0]).max():.0e}')
        print(f'   H[f | J_eq] from {H[0]:.4f} to {H[-1]:.1e}, rises {int((np.diff(H) > 0).sum())} times (largest {max(np.diff(H).max(), 0):.0e}); negative mass at most '
              f'{negative.max():.0e}; distance to the end state {dist[0]:.2f} at t = 0, {dist[-1]:.1e} at t = {TIMES[-1]:g}; Q(f, f) there {np.sqrt((X(f[-1])**2).sum()):.0e}', flush=True)
    for (n0, L0), (n1, L1) in zip(SIZES[:-1], SIZES[1:]):              # same theta: the small space is the first k < n0, l < L0 of the large
        f0_, f = runs[n0, L0][1], runs[n1, L1][1]; pad = np.zeros_like(f)
        pad[:, :n0, :L0 * L0] = f0_; diff = np.sqrt(((f - pad)**2).sum((1, 2)) / (f**2).sum((1, 2)))
        print(f'{(n0, L0)} against {(n1, L1)}: f differs by at most {diff.max():.0e} (relative, L^2(1/w))', flush=True)
    X, f, H, dist = runs[SIZES[-1]]
    np.savez(HERE / f'{CASE}.npz', t=TIMES, f=f, H=H, dist=dist, dist_small=runs[SIZES[-2]][3], H_small=runs[SIZES[-2]][2])
    for directional in (True, False):
        figure(X, f, H, runs[SIZES[-2]][2], exact, Ueq, teq, directional)


def marginal(F, x, z_nodes=48, z_max=5.):
    """int F(p) dp_z on the grid x (p_x) times x (p_y), F a function of points [..., 3]: Gauss-Legendre in p_z on [-z_max, z_max]."""
    zz, wz = np.polynomial.legendre.leggauss(z_nodes)
    px, py = np.meshgrid(x, x, indexing='xy')
    return sum(z_max * wgt * F(np.stack([px, py, np.full_like(px, z_max * z)], -1)) for z, wgt in zip(zz, wz))


def density(X, f):
    """p -> f(p) = w(p) sum f_j phi_j(p)."""
    return lambda p: np.exp(-(np.sqrt(1 + (p * p).sum(-1)) - 1) / X.theta) / X.axi.Z * X.ratio_at(f, p)


def figure(X, f, H, H_small, exact, Ueq, teq, directional=True):
    """<case>.png; directional = False leaves out row (b) (the part that depends on direction): <case>_short.png."""
    t = TIMES; M, P, E = X.moments(f)
    shots = (0, .5, 2, 8)
    x = np.linspace(-2.8, 2.8, 141)
    vals = [marginal(density(X, f[abs(t - s).argmin()]), x) for s in shots]
    vals.append(marginal(lambda p: np.exp(log_juttner(p, Ueq, teq)), x))
    last = r'end state $J_{\rm eq}$ (exact)'
    levels = np.linspace(0, max(v.max() for v in vals), 21)
    if directional:
        fig = plt.figure(figsize=(13, 10.6), layout='constrained')
        top, mid, bottom = fig.subfigures(3, 1, height_ratios=[1, 1, 1.05])
    else:
        fig = plt.figure(figsize=(13, 7.4), layout='constrained')
        top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.05])
    lab = iter('abcd')
    ax = top.subplots(1, 5, sharey=True)
    for A, v, title in zip(ax, vals, [f'$t = {s:g}$' for s in shots] + [last]):
        A.contourf(x, x, v, levels=levels, cmap='Blues'); A.contour(x, x, v, levels=levels[1::2], colors=INK2, linewidths=.3)
        A.set_aspect('equal'); A.set_title(title); A.set_xlabel('$p_x$')
        for s in ('top', 'right'):
            A.spines[s].set_visible(False)
    ax[0].set_ylabel('$p_y$')
    # the part that depends on direction (l > 0), integrated over p_z, each picture on its own scale
    aniso = (0, .5, 2, 8, 30) if directional else ()
    am = mid.subplots(1, 5, sharey=True) if directional else []
    for A, s_ in zip(am, aniso):
        c = f[abs(t - s_).argmin()].copy(); c[:, 0] = 0
        v = marginal(density(X, c), x); m = abs(v).max()
        A.contourf(x, x, v, levels=np.linspace(-m, m, 21), cmap='RdBu_r'); A.set_aspect('equal'); A.set_xlabel('$p_x$')
        A.set_title(f'$t = {s_:g}$: largest {m:.0e}')
        for s in ('top', 'right'):
            A.spines[s].set_visible(False)
    w = ', '.join(f'{a:g}' for a, _, _ in BLOBS)
    top.suptitle(f'({next(lab)}) four Jüttner blobs (weights {w}; four-velocity {U_BLOB:g} towards the corners of a tetrahedron, θ = {THETA_BLOB:g}), '
                 '$f$ integrated over $p_z$', x=.01, ha='left', fontsize=11)
    if directional:
        am[0].set_ylabel('$p_y$')
        mid.suptitle(f'({next(lab)}) the part of $f$ that depends on direction ($l > 0$), integrated over $p_z$: red above the average over directions, blue below; '
                     'each picture on its own scale', x=.01, ha='left', fontsize=11)
    B, C = bottom.subplots(1, 2)
    for A in (B, C):
        A.grid(color=GRID, lw=.8); A.set_axisbelow(True)
    series = [('mass', M, exact[0]), ('$p_x$', P[:, 0], exact[1][0]), ('$p_y$', P[:, 1], exact[1][1]), ('$p_z$', P[:, 2], exact[1][2]), ('energy', E, exact[2])]
    for (name, m, ex), col, ls in zip(series, (BLUE, AQUA, YELLOW, VIOLET, INK2), ('-', '--', '-.', ':', '-')):
        err = abs(m - ex) / (abs(ex) if abs(ex) > 1e-12 else 1)
        B.semilogy(t, np.maximum(err, 1e-18), color=col, lw=1.8, ls=ls,
                   label=f'{name}: {err.max():.0e}, ' + ('constant in time' if np.all(m == m[0]) else f'changes by {abs(m - m[0]).max():.0e}'))
    B.set_ylim(1e-18, 1); B.set_xlabel('$t$'); B.axhspan(1e-18, 1e-13, color=GRID, alpha=.5, lw=0); B.text(1, 3e-18, 'rounding', color=INK2, fontsize=8, va='bottom')
    B.set_title(f'({next(lab)}) conservation: |value − exact| / |exact| (absolute where exact = 0)'); B.legend(frameon=False, loc='upper right', fontsize=8.5)
    C.semilogy(t, np.maximum(H, 1e-30), color=BLUE, lw=2, label=f'$K+1 = L+1 = {X.n}$ ({X.n**3} functions)')
    C.semilogy(t, np.maximum(H_small, 1e-30), color=AQUA, lw=1.2, ls='--', label=f'$K+1 = L+1 = {SIZES[-2][0]}$ ({SIZES[-2][0]**3})')
    C.set_xlabel('$t$'); C.set_title(f'({next(lab)}) relative entropy ' + r'$H[f\,|\,J_{\rm eq}]$'); C.legend(frameon=False, fontsize=9)
    C.text(.97, .75, f'end state: Jüttner, θ = {teq:.4f}' + (f', $U$ = ({Ueq[0]:.3f}, {Ueq[1]:.3f}, {Ueq[2]:.3f})' if np.any(Ueq) else ', at rest')
           + f'\nbasis: Jüttner at rest, θ = {teq:.4f}; m = c = 1', transform=C.transAxes, ha='right', va='top', color=INK2, fontsize=9)
    save(fig, HERE / (f'{CASE}.png' if directional else f'{CASE}_short.png'))


def replot():
    """The figures again from <case>.npz, without the runs (python3 run.py <case> replot): <case>.png and <case>_short.png."""
    d = np.load(HERE / f'{CASE}.npz'); Ueq, teq = equilibrium(BLOBS); n, L = SIZES[-1]
    X = FullOperator(n, L, teq, assemble=False)
    for directional in (True, False):
        figure(X, d['f'], d['H'], d['H_small'], invariants(BLOBS), Ueq, teq, directional)


if __name__ == '__main__':
    replot() if 'replot' in sys.argv else main()
