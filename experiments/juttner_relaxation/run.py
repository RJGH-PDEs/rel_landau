"""Relaxation of round data under the relativistic Landau operator, theta = kT/mc^2 = 1: two Juttner distributions, at 0.5 and 1.5,
with the mass and energy of the Juttner at 1. Basis: polynomials in gamma times the Juttner (juttner/round.py).
Run: python3 run.py   (about 1 min)   ->  relaxation.npz, relaxation.png, and the checks printed."""
import sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parents[1]))
from juttner.diagnostics import entropy
from juttner.evolve import evolve
from juttner.plotting import AQUA, BLUE, INK, INK2, YELLOW, panels, plt, save, table
from juttner.round import RoundOperator, values

THETA, COLD, HOT, SIZES = 1., .5, 1.5, (20, 30)
TIMES = np.unique(np.r_[0, np.geomspace(.01, 100, 120), 1, 5, 20])


def start(X):
    """f0 / w as a function of r, and the two weights, so that f0 has mass 1 and the energy of w."""
    G, gam = X.grid, np.sqrt(1 + X.energy.r(X.grid.x)**2)
    shape = lambda T, g: -(g - 1) * (1 / T - 1 / THETA)                           # log(J_T / w), up to a constant
    norm = {T: G.weighted(shape(T, gam)).sum() for T in (COLD, HOT)}; E = {T: (G.weighted(shape(T, gam)) * gam).sum() / norm[T] for T in (COLD, HOT)}
    hot = (G.mean(gam) - E[COLD]) / (E[HOT] - E[COLD]); weights = {COLD: 1 - hot, HOT: hot}
    def log_ratio(r):
        g = np.sqrt(1 + r * r); return np.logaddexp(*[np.log(weights[T] / norm[T]) + shape(T, g) for T in (COLD, HOT)])
    return log_ratio, weights


# the checks. coulomb_rates_n12.csv: the decay rates of the round operator of the Coulomb paper, n = 12 (coulomb_landau, landau/radial.py,
# commit b1de4cc; Gabe's quadrature, an independent code), saved once so that this repo does not import that one.
X = RoundOperator(12, 'coulomb', 1.); a = np.sort(np.linalg.eigvalsh(X.linearized()[2:, 2:])); b = table(HERE / 'coulomb_rates_n12.csv')['rate']
print(f'with the Coulomb kernel, against the round operator of the Coulomb paper (n = 12): decay rates agree to {np.max(abs(a / b - 1)):.0e}')
rates = lambda X: np.sort(np.linalg.eigvalsh((lambda D: (D + D.T) / 2)(X.linearized()))[2:])
for th in (.01, .001):
    r = rates(RoundOperator(12, 'relativistic', th)) * th**1.5; print(f'theta = {th}: rates x theta^(3/2) differ from Coulomb by at most {np.max(abs(r / b - 1)):.1e}')

runs = {}
for n in SIZES:
    s = time.time(); X = RoundOperator(n, 'relativistic', THETA); build = time.time() - s
    more = RoundOperator(n, 'relativistic', THETA, n_x=2 * n + 80, n_c=241); D = X.linearized()
    log_ratio, weights = start(X); b0 = X.project(log_ratio)
    s = time.time(); g = evolve(X, b0, TIMES); run = time.time() - s
    H, negative = entropy(X.grid, g); runs[n] = X, g, H
    print(f'n = {n}: tensor {build:.1f} s, run to t = {TIMES[-1]:g} {run:.1f} s; Q(w, w) {abs(X.Q[:, 0, 0]).max():.0e}; D symmetric to {abs(D - D.T).max() / abs(D).max():.0e}, '
          f'smallest rate {rates(X)[0]:.4f}; more nodes change Q by {abs(X.Q - more.Q).max() / abs(X.Q).max():.0e}; start: weights {weights[COLD]:.4f}, {weights[HOT]:.4f}, '
          f'coefficients of 1 and gamma in g: {abs(g[:, :2]).max():.0e}; negative mass at most {negative.max():.0e}; H from {H[0]:.4f} to {H[-1]:.1e}, '
          f'always decreasing: {bool(np.all(np.diff(H) < 0))}', flush=True)
(X, g, H), (_, g20, H20) = runs[SIZES[-1]], runs[SIZES[0]]
print(f'n = {SIZES[0]} against {SIZES[-1]}: H differs by at most {np.max(abs(H20 / H - 1)):.0e} (relative)')

# the picture: f near the centre (linear), f / J out to the tail (log), and H
r = np.linspace(0, 20, 400); x = np.sqrt(1 + r * r) - 1; P = values(X.a, X.b, x)[0]; w = np.exp(-x) / X.Z
ratio = lambda gk: 1 + np.einsum('k,kn->n', gk[:, 0], P); log_ratio, _ = start(X)
SHOW = ((0, YELLOW), (1, AQUA), (5, BLUE), (20, INK2))
fig, (A, C, B) = panels(3, w=12, h=3.4)
k = r <= 5
for t, col in SHOW:
    A.plot(r[k], (w * ratio(g[abs(TIMES - t).argmin()]))[k], color=col, lw=1.6, label=f'$t = {t}$')
A.plot(r[k], w[k], color=INK, lw=.9, ls='--', label='Jüttner'); A.set_xlabel('$|p|$'); A.set_title('(a) $f$ near the centre'); A.legend(frameon=False, fontsize=8)
for t, col in SHOW:
    C.semilogy(r, ratio(g[abs(TIMES - t).argmin()]), color=col, lw=1.6)
C.semilogy(r, np.exp(log_ratio(r)), color=INK, lw=.8, ls=':', label='$f_0$, exact'); C.axhline(1, color=INK, lw=.9, ls='--')
C.set_xlabel('$|p|$'); C.set_title(r'(b) $f$ / Jüttner: the tail'); C.legend(frameon=False, fontsize=8, loc='upper left')
B.loglog(TIMES[1:], H[1:], color=BLUE, lw=2, label=f'$K+1 = {SIZES[-1]}$'); B.loglog(TIMES[1:], H20[1:], color=AQUA, lw=1, ls='--', label=f'$K+1 = {SIZES[0]}$')
B.set_xlabel('$t$'); B.set_title(r'(c) relative entropy $H[f\,|\,J]$'); B.legend(frameon=False)
save(fig, HERE / 'relaxation.png')
np.savez(HERE / 'relaxation.npz', t=TIMES, g=g, H=H, H20=H20)
