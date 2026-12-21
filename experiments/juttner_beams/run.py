"""Two unequal counter-streaming beams relax under the relativistic Landau operator: a first test of the Juttner basis on data
that is not round (axisymmetric, juttner/axisym.py). Units m = c = 1.

Initial data: f0 = a J(+u) + (1 - a) J(-u), J(U) the Juttner at temperature theta_b drifting along z with four-velocity U (lab mass
1 each). The end state is the Juttner J(n, theta_eq, U_eq) with the mass, momentum and energy of f0 (computed here in closed form,
with Bessel functions): drifting if a != 1/2. The basis is centred on a Juttner at rest. Three cases:
  mild:      a = 0.7, u = 0.5, theta_b = 0.6, basis theta = 0.8: overlapping beams; every size resolves f0 to < 2e-2, and the end state
             (drifting) converges spectrally.
  separated: a = 0.7, u = 1,   theta_b = 0.4, basis theta = 0.8: two distinct humps; f0 itself needs more functions (9e-2, 3e-2, 1e-2).
  symmetric: a = 0.5, u = 1,   theta_b = 0.4, basis theta = theta_eq: the same humps, no momentum; the end state is the basis weight
             itself (one coefficient), so nothing but time limits the approach to it.

Run: python3 run.py [mild|separated|symmetric]   (mild 1 min, the others ~10 min on 10 cores)
  ->  <case>.npz, <case>_2d.png, <case>_relaxation.png, and the checks printed."""
import sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from scipy.special import kve
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parents[1]))
from juttner.axisym import AxisymOperator
from juttner.diagnostics import entropy
from juttner.evolve import evolve
from juttner.plotting import INK, INK2, RAMP, panels, save

# beams (weight, four-velocity, temperature); (K + 1, L); basis temperature (None: theta_eq, so that the end state is the weight)
CASES = {'mild':      ([(.7, .5, .6), (.3, -.5, .6)], ((8, 6), (10, 8), (12, 10)), .8),
         'separated': ([(.7, 1., .4), (.3, -1., .4)], ((10, 8), (12, 12), (14, 16)), .8),
         'symmetric': ([(.5, 1., .4), (.5, -1., .4)], ((10, 8), (12, 12), (14, 16)), None)}
CASE = sys.argv[1] if len(sys.argv) > 1 else 'mild'
BEAMS, SIZES, BASIS = CASES[CASE]
TIMES = np.unique(np.r_[0, np.geomspace(.01, 100, 120), .5, 2, 8, 30, 60])


# --- exact facts about drifting Juttners, J(p) = exp(-(U0 gamma - U p_z) / th) / (U0 4 pi th K2(1/th)): lab mass 1
h = lambda th: kve(3, 1 / th) / kve(2, 1 / th)                          # enthalpy per particle, m = 1


def log_juttner(r, mu, U, th):
    U0 = np.sqrt(1 + U * U)
    return -(U0 * np.sqrt(1 + r * r) - U * r * mu - 1) / th - np.log(U0 * 4 * np.pi * th * kve(2, 1 / th))


def invariants(beams):
    """Mass, z-momentum, energy of sum a J(U, th): N^0 = n U0, T^{0z} = n h U0 U, T^{00} = n h U0^2 - n th, with n U0 = a."""
    return (sum(a for a, U, t in beams), sum(a * h(t) * U for a, U, t in beams),
            sum(a * (h(t) * np.sqrt(1 + U * U) - t / np.sqrt(1 + U * U)) for a, U, t in beams))


def equilibrium(beams):
    """(U, theta) of the drifting Juttner with the invariants of the beams (mass 1)."""
    _, P, E = invariants(beams)
    U_of = lambda th: brentq(lambda U: h(th) * U - P, -50, 50) if P else 0.     # no momentum: at rest, exactly
    th = brentq(lambda th: h(th) * np.sqrt(1 + U_of(th)**2) - th / np.sqrt(1 + U_of(th)**2) - E, 1e-3, 50)
    return U_of(th), th


THETA = BASIS or equilibrium(BEAMS)[1]                                  # basis temperature
NAME = lambda U: 'drifting Jüttner' if U else 'Jüttner at rest'         # of the end state


def main():
    Ueq, teq = equilibrium(BEAMS); exact = invariants(BEAMS)
    print(f'{CASE} beams: mass {exact[0]:.6f}, momentum {exact[1]:.6f}, energy {exact[2]:.6f}; equilibrium: {NAME(Ueq)}, U = {Ueq:.5f}, theta = {teq:.5f}; basis theta = {THETA:.5f}')
    runs = {}
    for n, L in SIZES:
        s = time.time(); X = AxisymOperator(n, L, THETA); build = time.time() - s
        r = X.energy.r(X.grid.x); logw = -(np.sqrt(1 + r * r) - 1) / THETA - np.log(X.Z)
        log_f0 = lambda r_, mu: np.logaddexp(*[np.log(a) + log_juttner(r_, mu, U, t) for a, U, t in BEAMS]) - logw[:, None]
        f0 = X.project(log_f0); G = X.grid
        trunc = np.sqrt(max(0, 1 - (f0**2).sum() / (G.weighted(2 * log_f0(r[:, None], G.mu[None])) * G.wmu / 2).sum()))   # || f0 - P f0 || / || f0 ||
        feq = X.project(lambda r_, mu: log_juttner(r_, mu, Ueq, teq) - logw[:, None])
        s = time.time(); g = evolve(X, f0, TIMES, scheme='etd'); run = time.time() - s
        f = g.copy(); f[:, 0, 0] += 1
        M = np.array(X.moments(f)); H, negative = entropy(X.grid, g)
        dist = np.sqrt(((f - feq)**2).sum((1, 2)) / (feq**2).sum())    # || f - feq || in L^2(1/w), relative
        runs[n, L] = X, f, feq, H, dist
        print(f'K+1 = {n}, L = {L} ({n * L} functions): tensor {build:.0f} s, run {run:.1f} s; '
              f'f0 resolved to {trunc:.0e}; Q(J, J) {abs(X.T[:, 0, 0]).max():.0e}; the linear part couples different l by {X.coupling():.0e}; rows of 1, gamma, p_z before set to 0: {X.residual:.0e}')
        print(f'   moments at t = 0 vs exact: mass {M[0, 0] - exact[0]:.0e}, momentum {M[1, 0] - exact[1]:.0e}, energy {M[2, 0] - exact[2]:.0e}; '
              f'drift over the run: {abs(M[0] - M[0, 0]).max():.0e}, {abs(M[1] - M[1, 0]).max():.0e}, {abs(M[2] - M[2, 0]).max():.0e}')
        print(f'   H[f | w] from {H[0]:.4f} to {H[-1]:.6f}, never increasing by more than {max(np.diff(H).max(), 0):.0e}; negative mass at most {negative.max():.0e}; '
              f'distance to the end state: {dist[0]:.3f} at t = 0, {dist[-1]:.1e} at t = {TIMES[-1]:g}; Q(f, f) there {np.sqrt((X(f[-1])**2).sum()):.0e}', flush=True)
    (n0, L0), (n1, L1) = SIZES[-2:]
    X, f, feq, H, dist = runs[n1, L1]; f_small = runs[n0, L0][1]
    pad = np.zeros_like(f); pad[:, :n0, :L0] = f_small
    print(f'K+1 = {n0}, L = {L0} against {n1}, {L1}: f differs by at most {np.sqrt(((f - pad)**2).sum((1, 2)) / (f**2).sum((1, 2))).max():.0e} (relative, L^2(1/w))')
    np.savez(HERE / f'{CASE}.npz', t=TIMES, f=f, feq=feq, H=H, **{f'dist_{n}_{L}': runs[n, L][4] for n, L in SIZES})
    figures(X, f, feq, H, {k: v[4] for k, v in runs.items()}, Ueq, teq)


def figures(X, f, feq, H, dists, Ueq, teq):
    at = lambda t: f[abs(TIMES - t).argmin()]
    w = lambda r: np.exp(-(np.sqrt(1 + r * r) - 1) / THETA) / X.Z
    # (1) f in the plane p_y = 0
    px, pz = np.meshgrid(np.linspace(-3, 3, 241), np.linspace(-3, 4, 281)); r = np.hypot(px, pz); mu = np.where(r > 0, pz / np.maximum(r, 1e-300), 1)
    shots = (0, .5, 2, 8, 100)
    vals = [w(r) * X.ratio_at(at(t), r, mu) for t in shots] + [w(r) * X.ratio_at(feq, r, mu)]
    top = max(v.max() for v in vals)
    fig, ax = panels(len(vals), w=15, h=3.4, sharey=True)
    for A, v, title in zip(ax, vals, [f'$t = {t:g}$' for t in shots] + [NAME(Ueq)]):
        A.contourf(px, pz, v, levels=np.linspace(0, top, 21), cmap='Blues'); A.contour(px, pz, v, levels=np.linspace(0, top, 21)[1::2], colors=INK2, linewidths=.3)
        A.set_aspect('equal'); A.set_title(title); A.set_xlabel('$p_x$'); A.grid(False)
    ax[0].set_ylabel('$p_z$')
    save(fig, HERE / f'{CASE}_2d.png')
    # (2) the cut along the z axis, the tail along z (log), and the approach to equilibrium
    fig, (A, B, C) = panels(3, w=13, h=3.5)
    z = np.linspace(-6, 6, 601); rz, mz = abs(z), np.sign(z) + (z == 0)
    eq = np.exp(log_juttner(rz, mz, Ueq, teq))
    for t, col in zip((0, .5, 2, 8, 100), RAMP):
        v = w(rz) * X.ratio_at(at(t), rz, mz); k = abs(z) <= 4
        A.plot(z[k], v[k], color=col, lw=1.5, label=f'$t = {t:g}$'); B.semilogy(z, np.maximum(v, 1e-30), color=col, lw=1.5)
    f0 = np.exp(np.logaddexp(*[np.log(a) + log_juttner(rz, mz, U, t) for a, U, t in BEAMS]))
    A.plot(z[abs(z) <= 4], f0[abs(z) <= 4], color=INK2, lw=.9, ls=':', label='$f_0$, exact'); B.semilogy(z, f0, color=INK2, lw=.9, ls=':')
    A.plot(z[abs(z) <= 4], eq[abs(z) <= 4], color=INK, lw=.9, ls='--', label=NAME(Ueq)); B.semilogy(z, eq, color=INK, lw=.9, ls='--')
    A.set_xlabel('$p_z$  ($p_x = p_y = 0$)'); A.set_title('(a) $f$ along the beam axis'); A.legend(frameon=False, fontsize=8)
    B.set_xlabel('$p_z$'); B.set_title('(b) the same, log scale'); B.set_ylim(1e-8, 1)
    for (n, L), col in zip(SIZES, RAMP[::2]):
        C.semilogy(TIMES, dists[n, L], color=col, lw=1.6, label='$K+1 = %d$, $L = %d$' % (n, L))
    C.set_xlabel('$t$'); C.set_title(r'(c) $\|f - J_{\rm eq}\| / \|J_{\rm eq}\|$, ' + NAME(Ueq)); C.legend(frameon=False, fontsize=8)
    save(fig, HERE / f'{CASE}_relaxation.png')


if __name__ == '__main__':
    main()
