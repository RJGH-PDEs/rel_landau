"""Two species relax to a common Juttner: temperature and momentum exchange (docs/notes/juttner_species, juttner/species.py), axisymmetric.

Initial data: species 1 (mass ratio 1) a Juttner at T0 = 0.4 drifting with four-velocity U = +0.2 along z; species 2 (mass ratio mu)
a Juttner at T0 = 0.15 drifting the other way, with U fixed by zero total momentum; densities 1 and 1, charges 1. Temperatures in
units m_1 c^2. The end state is both species at rest at a common T (from the total energy, in closed form), which is the basis weight
of each species: theta_a = T / mu_a. Cases: mu = 1 ('equal'), 4, 25, and 1836.15 ('proton': electrons and protons).

Run: python3 run.py [equal|ratio4|ratio25|proton]   (~2-6 min each, one process, < 1 GB)  ->  <case>.npz, <case>.png, and the checks.
     python3 run.py <case> replot              the figure again, from <case>.npz"""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parents[1]))
from juttner.plotting import AQUA, BLUE, INK2, VIOLET, YELLOW, panels, save  # noqa: E402
from juttner.species import Mixture, drifting  # noqa: E402

CASES = {'equal': 1., 'ratio4': 4., 'ratio25': 25., 'proton': 1836.15267}      # proton: the electron-proton mass ratio
CASE = sys.argv[1] if len(sys.argv) > 1 else 'equal'
MU = (1., CASES[CASE]); Z = (1., 1.); DENS = (1., 1.); T0 = (.4, .15); U1 = .2
SIZES = ((10, 8), (14, 12))                                                       # (K + 1, L + 1)
H_MAX = np.inf if CASE == 'proton' else .5          # proton: steps 0.5% of t without a cap (the exchange is ~4e3 times slower than the
REFINE = 2 if CASE == 'proton' else 1               # fastest rate); against steps of at most 0.5: temperatures 9e-8 at (10, 8)
U2 = -MU[0] * DENS[0] * drifting(T0[0] / MU[0], 1.)[1] * U1 / (MU[1] * DENS[1] * drifting(T0[1] / MU[1], 1.)[1])   # <u_z> = h U
U = (U1, U2)


def run(nk, L, times=None):
    t0 = time.time()
    M = Mixture(MU, Z, DENS, nk, L, T0=T0, U=U); t_build = time.time() - t0
    F0 = np.array([M.juttner(a, T0[a], U[a]) for a in range(2)])
    D = M.linear(); s = np.repeat(np.sqrt(M.n_dens), nk * L); lam = np.linalg.eigvalsh((D / s[:, None] * s[None, :] + (D / s[:, None] * s[None, :]).T) / 2)
    slow = np.sort(lam)[4]                                                         # after the four invariants
    times = np.unique(np.r_[0, np.geomspace(.01, 30 / slow, 150)]) if times is None else times      # the first size sets the times
    t0 = time.time(); F = M.evolve(F0, times, refine=REFINE, h_max=H_MAX); t_run = time.time() - t0
    return M, times, F, dict(build=t_build, run=t_run, slow=slow, rates=lam)


def diagnostics(M, F):
    m = M.moments(F.transpose(1, 0, 2))                                            # [species, 3, time]
    mom, en = M.totals(F.transpose(1, 0, 2))
    T = M.temperatures(F.transpose(1, 0, 2))
    H = M.entropy(F.transpose(1, 0, 2))                                            # [species, 2, time]
    E = M.equilibrium(); w = 1 / np.sqrt(M.n_dens)[None, :, None]
    dist = np.sqrt((((F - E) * w)**2).sum((1, 2)))
    return dict(mass=m[:, 0], uz=m[:, 1] / m[:, 0], energy=en, momentum=mom, T=T, H=H[:, 0].sum(0), negative=H[:, 1].max(0), dist=dist)


def main():
    print(f'{CASE}: mass ratios {MU}, charges {Z}, densities {DENS}; T0 = {T0}, U = ({U[0]:+.4f}, {U[1]:+.4f}) (total momentum 0)')
    out, times = {}, None
    for nk, L in SIZES:
        M, times, F, info = run(nk, L, times); d = diagnostics(M, F); out[nk, L] = (M, times, F, d)
        Hs = d['H']; rises = np.diff(Hs) > 1e-15 * Hs[0]
        print(f'K+1 = {nk}, L+1 = {L} ({2 * nk * L} functions): end T = {M.T:.10f} (theta = {M.theta[0]:.5f}, {M.theta[1]:.5f}); '
              f'tensors {info["build"]:.0f} s, run {info["run"]:.0f} s to t = {times[-1]:.0f} (slowest rate {info["slow"]:.2e})')
        print(f'   moments: mass change {abs(d["mass"] - d["mass"][:, :1]).max():.0e}, total momentum {abs(d["momentum"]).max():.0e}, '
              f'total energy change {abs(d["energy"] - d["energy"][0]).max() / d["energy"][0]:.0e} (relative); asymmetry of D {M.asymmetry:.0e}')
        print(f'   temperatures: {d["T"][0, 0]:.4f}, {d["T"][1, 0]:.4f} at t = 0 -> {d["T"][0, -1]:.10f}, {d["T"][1, -1]:.10f} '
              f'(end state {M.T:.10f}); <u_z>: {d["uz"][0, 0]:+.4f}, {d["uz"][1, 0]:+.4f} -> {d["uz"][0, -1]:+.0e}, {d["uz"][1, -1]:+.0e}')
        print(f'   entropy {Hs[0]:.4f} -> {Hs[-1]:.1e}, rises {rises.sum()} times; negative mass at most {d["negative"].max():.0e}; '
              f'distance to the end state {d["dist"][0]:.3f} -> {d["dist"][-1]:.1e}')
    (n0, L0), (n1, L1) = SIZES
    M0, t0, F0, d0 = out[n0, L0]; M1, t1, F1, d1 = out[n1, L1]
    common = np.zeros_like(F1).reshape(len(t1), 2, n1, L1); common[:, :, :n0, :L0] = F0.reshape(len(t0), 2, n0, L0)
    if len(t0) == len(t1) and np.allclose(t0, t1):
        diff = np.sqrt(((common.reshape(F1.shape) - F1)**2).sum((1, 2)) / (F1**2).sum((1, 2)))
        print(f'{(n0, L0)} against {(n1, L1)}: f differs by at most {diff.max():.0e} (relative, L^2(1/w)); temperatures by '
              f'{abs(d0["T"] - d1["T"]).max():.0e}')
    else:
        print(f'{(n0, L0)} against {(n1, L1)}: different time grids (slowest rates differ); temperatures at the end '
              f'{abs(d0["T"][:, -1] - d1["T"][:, -1]).max():.0e}')
    np.savez(HERE / f'{CASE}.npz', times=t1, F=F1, T=d1['T'], uz=d1['uz'], H=d1['H'], dist=d1['dist'], energy=d1['energy'],
             momentum=d1['momentum'], mass=d1['mass'], mu=MU, T0=T0, U=U, T_end=M1.T, sizes=SIZES)
    figure(M1.T, 2 * n1 * L1, t1, d1)


def figure(T_end, functions, t, d):
    fig, ax = panels(4, w=15, h=3.6); tt = t[1:]
    a = ax[0]
    for s, c in ((0, BLUE), (1, YELLOW)):
        a.plot(tt, d['T'][s, 1:], color=c, lw=1.6, label=f'species {s + 1} (mass ratio {MU[s]:g})')
    a.axhline(T_end, color=INK2, lw=1, ls='--', label=f'end state T = {T_end:.4f}')
    a.set(xscale='log', xlabel='$t$', title='(a) temperature $T_a = \\mu_a\\,\\theta(\\langle\\gamma\\rangle_a)$'); a.legend(frameon=False, fontsize=8, loc='center left')
    a = ax[1]
    for s, c in ((0, BLUE), (1, YELLOW)):
        a.plot(tt, abs(d['uz'][s, 1:]), color=c, lw=1.6, label=f'species {s + 1}')
    a.set(xscale='log', yscale='log', xlabel='$t$', title='(b) drift $|\\langle u_z\\rangle_a|$'); a.legend(frameon=False, fontsize=8)
    a = ax[2]; floor = 1e-17
    a.plot(tt, np.maximum(abs(d['mass'][:, 1:] - d['mass'][:, :1]).max(0), floor), color=BLUE, lw=1.6, label='masses (each)')
    a.plot(tt, np.maximum(abs(d['momentum'][1:]), floor), color=AQUA, lw=1.6, ls='--', label='total momentum')
    a.plot(tt, np.maximum(abs(d['energy'][1:] - d['energy'][0]) / d['energy'][0], floor), color=VIOLET, lw=1.6, ls=':', label='total energy (relative)')
    a.set(xscale='log', yscale='log', ylim=(1e-18, 1e-1), xlabel='$t$', title='(c) conservation: change from $t = 0$'); a.legend(frameon=False, fontsize=8)
    a = ax[3]
    a.plot(tt, d['H'][1:], color=BLUE, lw=1.6, label='$\\sum_a H[g_a\\,|\\,n_a w_a]$')
    a.plot(tt, d['dist'][1:], color=AQUA, lw=1.6, ls='--', label='distance to the end state')
    a.set(xscale='log', yscale='log', xlabel='$t$', title='(d) entropy and distance'); a.legend(frameon=False, fontsize=8)
    fig.suptitle(f'two species, mass ratio {MU[1]:g}: Jüttners at $T_0$ = {T0[0]}, {T0[1]} drifting against each other '
                 f'($U$ = {U[0]:+.3f}, {U[1]:+.3f}); {functions} functions', x=.01, ha='left', fontsize=11)
    save(fig, HERE / f'{CASE}.png')


def replot():
    z = np.load(HERE / f'{CASE}.npz'); (n1, L1) = z['sizes'][-1]
    figure(float(z['T_end']), 2 * n1 * L1, z['times'], {k: z[k] for k in ('T', 'uz', 'H', 'dist', 'energy', 'momentum', 'mass')})


if __name__ == '__main__':
    replot() if 'replot' in sys.argv else main()
