"""Temperature equilibration against Spitzer: the two-species scheme in the non-relativistic limit (docs/notes/juttner_species).

The reference, from the normalised equation of the note (eq. (2)) in the limit Phi -> (|y|^2 I - y y) / |y|^3: for two Maxwellians,
    dW_a/dt = -dW_b/dt = (4 / sqrt(2 pi)) Z_a^2 Z_b^2 n_a n_b (T_b - T_a) / (mu_a mu_b (theta_a + theta_b)^(3/2)),   theta_a = T_a / mu_a,
i.e. dT_a/dt = nu_ab (T_b - T_a) with W_a = 3 n_a T_a / 2 and
    nu_ab = (8 / (3 sqrt(2 pi))) Z_a^2 Z_b^2 n_b sqrt(mu_a mu_b) / (mu_a T_b + mu_b T_a)^(3/2):
Spitzer's mass and temperature dependence. (Derivation: centre-of-mass and relative velocities make the two Gaussians independent;
Phi annihilates the relative velocity, tr Phi = 2 / |y|, <1 / |y|> = 2 sqrt(kappa / pi).) In physical units, with the Landau constant
e^4 ln(Lambda) / (8 pi eps_0^2), the prefactor is 1.75e-19 (cgs, T in eV), against 1.8e-19 in the NRL formulary.

1. the initial energy-exchange rate of two Juttners at temperatures (2 s, s) (units m_1 c^2), for mass ratios 1, 4, 25, 1836
   (electron-proton) and 7294 with Z = 2 (electron-alpha), s = 1e-2 ... 1e-5: the relative difference from Spitzer is the relativistic
   correction, so it should be ~ s;
2. cold electrons and a heavy species (s = 1e-4, 51 eV; mass ratios 459, 1836 = proton, 7345) in time, against the Spitzer ODE and
   against the ODE with the scheme's own rate for Juttners. Spitzer assumes each species stays Maxwellian; in the scheme the electrons
   are distorted from a Juttner by ~ m_e / m_i (energy exchange with the heavy species is velocity dependent, and the electrons'
   self-collisions are only ~ m_i / m_e times faster), and the temperatures differ from Spitzer's by the same order.

    python3 spitzer.py      # ~4 min, one process  ->  spitzer.png, spitzer.npz"""
import sys
import time
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parents[1]))
from juttner.plotting import AQUA, BLUE, INK2, RAMP, VIOLET, YELLOW, panels, save  # noqa: E402
from juttner.species import Mixture, mean_kinetic  # noqa: E402

PREFACTOR = 4 / np.sqrt(2 * np.pi)
PAIRS = [('electron-electron', 1., 1.), ('mass ratio 4', 4., 1.), ('mass ratio 25', 25., 1.),
         ('electron-proton', 1836.15267, 1.), ('electron-alpha', 7294.29954, 2.)]
SCALES = (1e-2, 1e-3, 1e-4, 1e-5)


def spitzer_power(mu, Z, n, T):
    """dW_1/dt (energy into species 1) for Maxwellians at temperatures T (non-relativistic)."""
    th = np.asarray(T) / np.asarray(mu)
    return PREFACTOR * (Z[0] * Z[1])**2 * n[0] * n[1] * (T[1] - T[0]) / (mu[0] * mu[1] * (th[0] + th[1])**1.5)


def rates(nk=16, L=2):
    """[pair, scale]: code / Spitzer - 1 for the energy-exchange rate dW_1/dt at t = 0 (two sizes: nk and nk + 8)."""
    out = np.zeros((len(PAIRS), len(SCALES), 2))
    for i, (name, mu, Zi) in enumerate(PAIRS):
        for j, s in enumerate(SCALES):
            for m, k in enumerate((nk, nk + 8)):
                T0 = (2 * s, s); M = Mixture([1, mu], [1, Zi], [1, 1], k, L, T0=T0)
                F0 = np.array([M.juttner(a, T0[a]) for a in range(2)])
                dW = M.mu * M.kinetic(M(F0))                                           # d/dt of mu_a int (gamma - 1) g_a
                out[i, j, m] = dW[0] / spitzer_power(M.mu, M.Z, M.n_dens, T0) - 1
            print(f'{name:18s} T0 = ({2 * s:.0e}, {s:.0e}): code / Spitzer - 1 = {out[i, j, 0]:+.3e} (K+1 = {nk}), '
                  f'{out[i, j, 1]:+.3e} (K+1 = {nk + 8}); energy balance dW_1 + dW_2 = {abs(dW.sum()) / abs(dW[0]):.0e} (relative)')
    return out


def own_rate(M):
    """dT/dt from the scheme itself for Juttners at temperatures T (each species kept Juttner: Spitzer's assumption, without the
    non-relativistic approximation), with the exact relativistic heat capacities."""
    def rate(t, T):
        G = np.array([M.juttner(a, T[a]) for a in range(2)]); dW = M.mu * M.kinetic(M(G))
        cap = [M.mu[a] * (mean_kinetic(T[a] / M.mu[a] * (1 + 1e-6)) - mean_kinetic(T[a] / M.mu[a] * (1 - 1e-6))) / (2e-6 * T[a])
               for a in range(2)]
        return [dW[0] / cap[0], dW[1] / cap[1]]
    return rate


def run(mu, s=1e-4, nk=16, L=2, check_steps=False):
    """Electrons and a heavy species (mass ratio mu) at (2 s, s) in time; against the Spitzer ODE and against the ODE with the scheme's
    own Juttner rate. Their difference from the scheme is the distortion of the electrons from a Juttner, ~ m_e / m_i."""
    T0 = (2 * s, s); M = Mixture([1, mu], [1, 1], [1, 1], nk, L, T0=T0)
    F0 = np.array([M.juttner(a, T0[a]) for a in range(2)])
    D = M.linear(); fast = abs(np.linalg.eigvalsh((D + D.T) / 2)).max()
    rate = own_rate(M); tau = abs((T0[1] - T0[0]) / rate(0, T0)[0])                 # exchange time
    times = np.unique(np.r_[0, np.geomspace(.25 / fast, 12 * tau, 100)])
    t0 = time.time(); F = M.evolve(F0, times, refine=2, h_max=np.inf, h_min=.25 / fast); cost = time.time() - t0
    T = M.temperatures(F.transpose(1, 0, 2))
    nu = lambda T_: spitzer_power([1, mu], [1, 1], [1, 1], T_) / 1.5
    sp = solve_ivp(lambda t, T_: [nu(T_), -nu(T_)], (0, times[-1]), T0, t_eval=times, rtol=1e-12, atol=1e-20, method='DOP853').y
    ow = solve_ivp(rate, (0, times[-1]), T0, t_eval=times, rtol=1e-11, atol=1e-20, method='DOP853').y
    dist = np.array([np.linalg.norm(F[j, 0] - M.juttner(0, T[0, j])) / np.linalg.norm(M.juttner(0, T[0, j])) for j in range(len(times))])
    kin = M.mu[:, None] * M.kinetic(F.transpose(1, 0, 2))
    print(f'mu = {mu:7.1f}, T0 = ({2 * s:.0e}, {s:.0e}): fastest rate {fast:.1e}, exchange time {tau:.2e}, run to {times[-1]:.1e} in {cost:.0f} s')
    print(f'   |T - T_Spitzer| / s at most {abs(T - sp).max() / s:.1e}; |T - T_(own Juttner rate)| / s at most {abs(T - ow).max() / s:.1e}; '
          f'electrons from the Juttner at their T: at most {dist.max():.1e}; end T {T[0, -1]:.8e} (exact {M.T:.8e})')
    print(f'   total kinetic energy change {abs(kin.sum(0) - kin.sum(0)[0]).max() / kin.sum(0)[0]:.0e}, masses '
          f'{abs(M.moments(F.transpose(1, 0, 2))[:, 0] - 1).max():.0e} (relative; rounding, amplified by the stiffness: rates up to {fast:.0e})')
    if check_steps:
        F2 = M.evolve(F0, times, refine=4, h_max=np.inf, h_min=.25 / fast)
        print(f'   steps halved again: temperatures change by {abs(M.temperatures(F2.transpose(1, 0, 2)) - T).max() / s:.0e} (relative to s)')
    return dict(mu=mu, s=s, times=times, tau=tau, T=T, spitzer=sp, own=ow, dist=dist, T_end=M.T)


def figure(table, runs):
    fig, ax = panels(3, w=15, h=4.2)
    a = ax[0]
    for i, (name, mu, Zi) in enumerate(PAIRS):
        a.plot(SCALES, abs(table[i, :, 1]), 'o-', color=[BLUE, AQUA, YELLOW, VIOLET, INK2][i], lw=1.4, ms=4,
               label=f'{name} ($\\mu$ = {mu:g}' + (', $Z$ = 2)' if Zi != 1 else ')'))
    a.plot(SCALES, 4.4 * np.array(SCALES), color=INK2, lw=.8, ls=':', label='$\\propto T$')
    a.set(xscale='log', yscale='log', xlabel='temperature scale $s$ (data at $2s$, $s$; units $m_ec^2$)',
          title='(a) initial exchange rate: |scheme / Spitzer $-$ 1|'); a.legend(frameon=False, fontsize=7.5)
    r = next(r for r in runs if abs(r['mu'] - 1836.15267) < 1); s = r['s']; t = r['times'][1:]
    a = ax[1]
    for k, (c, lab) in enumerate(((BLUE, 'electrons'), (YELLOW, 'protons'))):
        a.plot(t, r['T'][k, 1:] / s, color=c, lw=1.8, label=f'{lab}, scheme')
        a.plot(t, r['spitzer'][k, 1:] / s, color=INK2, lw=1, ls='--', label='Spitzer' if k == 0 else None)
    a.set(xscale='log', xlabel='$t$', ylabel='$T_a / s$', title=f'(b) electrons and protons, $s$ = {s:g} ({s * 511e3:.0f} eV)')
    a.legend(frameon=False, fontsize=8)
    a = ax[2]
    for r, c in zip(runs, RAMP[1::1]):
        x = r['times'][1:] / r['tau']
        a.plot(x, abs(r['T'][0, 1:] - r['own'][0, 1:]) / r['s'], color=c, lw=1.6, label=f'$|T_e - T_{{\\rm Juttner\\ rate}}| / s$, $\\mu$ = {r["mu"]:.0f}')
        a.plot(x, r['dist'][1:], color=c, lw=1, ls=':')
    a.plot([], [], color=INK2, lw=1, ls=':', label='electrons: distance from a Jüttner')
    a.set(xscale='log', yscale='log', ylim=(1e-8, 3e-2), xlabel='$t$ / exchange time',
          title='(c) what Spitzer leaves out: ~ $m_e / m_i$'); a.legend(frameon=False, fontsize=7.5, loc='upper left')
    fig.suptitle('two species against Spitzer: the relativistic scheme in the non-relativistic limit', x=.01, ha='left', fontsize=11)
    save(fig, HERE / 'spitzer.png')


if __name__ == '__main__':
    t0 = time.time()
    table = rates()
    runs = [run(mu, check_steps=mu == 1836.15267) for mu in (1836.15267 / 4, 1836.15267, 1836.15267 * 4)]
    np.savez(HERE / 'spitzer.npz', table=table, scales=SCALES, pairs=[p[0] for p in PAIRS],
             **{f'{k}_{i}': v for i, r in enumerate(runs) for k, v in r.items()})
    figure(table, runs)
    print(f'total {time.time() - t0:.0f} s')
