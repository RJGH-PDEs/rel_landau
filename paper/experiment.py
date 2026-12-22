"""The experiment of paper/main.tex (Section "One experiment: two beams"): two unequal beams relax to a drifting Juttner. Units m = c = 1.

    python3 paper/experiment.py        (~2 min, 4 processes)  ->  data/beams.csv, beams_exact.csv, beams_curves.npz, figures/beams.pdf
    python3 paper/experiment.py replot   the figure again, from data/ (instant)

f0 = 0.7 J(+u) + 0.3 J(-u), J(U) the Juttner at temperature theta_b drifting along z with four-velocity U, mass 1 each. The end state is the drifting
Juttner with the same mass, momentum and energy, known in closed form (Bessel functions); it is not the weight w. Errors are in L^2(1/w), relative,
against the coefficients of the exact functions in a larger basis (REF) at the same theta: the bases are nested and orthonormal, so the sum of the
squares of the differences is the squared error, the part outside the small space included.
paper/check.py turns data/beams.csv into the numbers of the text."""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

for v in ('VECLIB_MAXIMUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(v, '1')                                       # before numpy is imported, here and in the workers
import numpy as np  # noqa: E402
from scipy.optimize import brentq  # noqa: E402
from scipy.special import kve  # noqa: E402

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent))
from juttner.axisym import AxisymOperator  # noqa: E402
from juttner.diagnostics import entropy  # noqa: E402
from juttner.evolve import evolve  # noqa: E402
from juttner.plotting import AQUA, BLUE, GRID, INK, INK2, RAMP, panels, save, write  # noqa: E402

U, THETA_B, THETA = .5, .6, .8                                          # the beams; the basis
BEAMS = ((.7, U), (.3, -U))
SIZES, REF = ((8, 6), (10, 8), (12, 10), (14, 12), (16, 14)), (24, 20)  # (K + 1, number of degrees l)
TIMES = np.unique(np.r_[0, np.geomspace(.01, 150, 130), .5, 2, 8])
SHOTS = (0, .5, 2, 8, 150)
Z_AXIS = np.linspace(-3, 4, 351)                                       # p_z, for the cuts

h = lambda th: kve(3, 1 / th) / kve(2, 1 / th)                          # enthalpy per particle


def log_juttner(r, mu, U, th):
    """log of J = exp(-(U0 gamma - U p_z) / th) / (4 pi th K_2(1 / th) U0), mass 1 in the lab frame."""
    U0 = np.sqrt(1 + U * U)
    return -(U0 * np.sqrt(1 + r * r) - U * r * mu - 1) / th - np.log(U0 * 4 * np.pi * th * kve(2, 1 / th))


def log_f0(r, mu):
    return np.logaddexp(*[np.log(a) + log_juttner(r, mu, V, THETA_B) for a, V in BEAMS])


def moments(V, th):
    """Momentum and energy of J(V, th) per unit mass: h V and h V0 - th / V0."""
    V0 = np.sqrt(1 + V * V); return h(th) * V, h(th) * V0 - th / V0


def end_state(P, E):
    """(U, theta) of the drifting Juttner of mass 1 with momentum P and energy E."""
    U_of = lambda th: P / h(th)
    th = brentq(lambda t: moments(U_of(t), t)[1] - E, .1, 5, xtol=1e-15, rtol=1e-15); return U_of(th), th


def on_basis(X, log_f):
    """Coefficients of f in the basis of X, from log f."""
    return X.project(lambda r, mu: log_f(r, mu) + (np.sqrt(1 + r * r) - 1) / THETA + np.log(X.Z))


def norm(v):
    return np.sqrt((v**2).sum((-2, -1)))


def error(f, ref):
    """|| f - f_ref || / || f_ref ||, f in a smaller basis than ref."""
    d = np.broadcast_to(-ref, f.shape[:-2] + ref.shape).copy(); d[..., :f.shape[-2], :f.shape[-1]] += f; return norm(d) / norm(ref)


def job(n, L, refine):
    """g at TIMES, and what needs the operator (only for refine = 1)."""
    t = time.time(); X = AxisymOperator(n, L, THETA); build = time.time() - t
    f0 = on_basis(X, log_f0); t = time.time(); g = evolve(X, f0, TIMES, scheme='etd', refine=refine); run = time.time() - t
    if refine > 1:
        return g
    f = g.copy(); f[:, 0, 0] += 1; H, negative = entropy(X.grid, g)
    return g, f0, np.array(X.moments(f)), H, negative, norm(X(f[-1])), X.residual, build, run


def main():
    P, E = (sum(a * moments(V, THETA_B)[j] for a, V in BEAMS) for j in (0, 1)); exact = np.array([1, P, E]); Ue, te = end_state(P, E)
    log_end = lambda r, mu: log_juttner(r, mu, Ue, te)
    R = AxisymOperator(*REF, THETA, assemble=False); f0_ref, end_ref = on_basis(R, log_f0), on_basis(R, log_end)
    jobs = [(n, L, k) for n, L in SIZES[::-1] for k in (2, 1)]          # the longest first
    with ProcessPoolExecutor(min(4, os.cpu_count()), mp_context=get_context('spawn')) as pool:
        done = dict(zip(jobs, pool.map(job, *zip(*jobs))))
    rows, runs = [], {}
    for n, L in SIZES:
        g, f0, M, H, negative, Q_end, residual, build, run = done[n, L, 1]; f = g.copy(); f[:, 0, 0] += 1
        dist = error(f, end_ref); runs[n, L] = f, dist
        rows.append((n, L, error(f0, f0_ref), dist[0], dist[-1], error(end_ref[:n, :L], end_ref), abs(M[:, 0] - exact).max(), abs(M - M[:, :1]).max(),
                     norm(g - done[n, L, 2]).max(), H[0], H[-1], max(np.diff(H).max(), 0), negative.max(), Q_end, residual, build, run))
        print(' '.join(f'{v:.3g}' for v in rows[-1]), flush=True)
    write(HERE / 'data' / 'beams.csv', ['n', 'L', 'f0_error', 'dist_start', 'dist_end', 'end_projection', 'moments_error', 'moments_drift', 'time_error', 'H_start', 'H_end',
                                        'H_rise', 'negative', 'Q_end', 'invariant_rows', 'build_s', 'run_s'], rows)
    write(HERE / 'data' / 'beams_exact.csv', ['momentum', 'energy', 'U_end', 'theta_end'], [(P, E, Ue, te)])
    X = AxisymOperator(*SIZES[-1], THETA, assemble=False); f = runs[SIZES[-1]][0]; r, mu = abs(Z_AXIS), np.where(Z_AXIS < 0, -1., 1.)
    w = np.exp(-(np.sqrt(1 + r * r) - 1) / THETA) / X.Z
    np.savez_compressed(HERE / 'data' / 'beams_curves.npz', cuts=[w * X.ratio_at(f[abs(TIMES - t).argmin()], r, mu) for t in SHOTS], dist=[runs[s][1] for s in SIZES])
    figure()


def figure():
    rows, exact = (np.genfromtxt(HERE / 'data' / name, delimiter=',', names=True) for name in ('beams.csv', 'beams_exact.csv'))
    curves = np.load(HERE / 'data' / 'beams_curves.npz'); z = Z_AXIS; r, mu = abs(z), np.where(z < 0, -1., 1.)
    fig, _ = panels(1, w=7, h=5.2); fig.clear(); ax = fig.subplot_mosaic('AA;BC')      # printed at the width of the text, 13.3 cm
    A, B, C = (ax[k] for k in 'ABC')
    for t, cut, c in zip(SHOTS, curves['cuts'], RAMP):
        A.plot(z, cut, color=c, lw=2, label=f'$t = {t:g}$')
    A.plot(z, np.exp(log_f0(r, mu)), color=INK, lw=1, ls=':', label='exact $f_0$'); A.plot(z, np.exp(log_juttner(r, mu, exact['U_end'], exact['theta_end'])), color=INK, lw=1, ls='--', label='exact end state')
    A.set(xlabel='$p_z$  ($p_x = p_y = 0$)', title='(a) $f$ along the beam axis'); A.set_ylim(0, .048); A.legend(frameon=False, fontsize=8.5, loc='upper right')
    for (n, L), dist, c in zip(SIZES, curves['dist'], RAMP):
        B.semilogy(TIMES, dist, color=c, lw=2); B.text(TIMES[-1], 1.4 * dist[-1], f'{n} × {L}', color=INK2, fontsize=8.5, ha='right', va='bottom')
    B.set(xlabel='$t$', title='(b) distance to the end state')
    N = rows['n'] * rows['L']
    for j, c, m, name in (('f0_error', BLUE, 'o', '$f_0$, projected'), ('dist_end', AQUA, 's', f'end state, at $t = {TIMES[-1]:g}$')):
        C.semilogy(N, rows[j], color=c, marker=m, ms=6, lw=2, label=name)
    C.set(xlabel='number of functions', title='(c) relative error'); C.set_ylim(top=1); C.legend(frameon=False, fontsize=8.5)
    for a in (A, B, C):
        a.grid(color=GRID, lw=.8); a.set_axisbelow(True); a.tick_params(labelcolor=INK2)
    save(fig, HERE / 'figures' / 'beams.pdf')


if __name__ == '__main__':
    figure() if 'replot' in sys.argv else main()
