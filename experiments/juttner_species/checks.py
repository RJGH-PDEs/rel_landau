"""Checks of the two-species scheme (docs/notes/juttner_species/species.tex, juttner/species.py), axisymmetric data.

    python3 experiments/juttner_species/checks.py        # ~1 min, one process

1. cross tensors: layers (1D angular integrals) against brute (all angles), for two different bases;
2. one species: Mixture with S = 1 against AxisymOperator;
3. identical species: two species of the same mass, charge and basis evolve as one (sum of the equations = one-species scheme);
4. conservation (Proposition 1): rows of the invariants before they are made exact, and the totals for random data;
5. equilibrium (Proposition 2): B(E, E) = 0 when mu_a theta_a is common, and not otherwise;
6. linearised operator: symmetric in sum_a |F^a|^2 / n_a, eigenvalues >= 0 (the discrete trace of the H-theorem)."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from juttner.axisym import AxisymOperator  # noqa: E402
from juttner.check import brute  # noqa: E402
from juttner.species import Mixture, halves  # noqa: E402


def cross(n=5, L=4):
    print('1. cross tensors, layers against all the angles (relative):')
    for tp, tq in ((.3, .9), (.9, .3), (.05, .6)):
        Xp, Xq = AxisymOperator(n, L, tp, assemble=False), AxisymOperator(n, L, tq, assemble=False)
        Lp, Lq = halves(Xp, Xq); Bp, Bq = brute(Xp, Xq, n_x=n + 60 if tp > tq else None)
        top = max(abs(Bp).max(), abs(Bq).max())
        print(f'   theta {tp} at p, {tq} at q: P {abs(Lp - Bp).max() / top:.0e}, R {abs(Lq - Bq).max() / top:.0e}')


def one(n=6, L=5, T=.7):
    M = Mixture([1], [1], [1], n, L, T=T); X = AxisymOperator(n, L, T)
    F = np.random.default_rng(0).normal(size=(1, n * L)) * .1; F[0, 0] = 1
    a, b = M(F)[0], X(F[0].reshape(n, L)).ravel()
    print(f'2. one species: Mixture against AxisymOperator {abs(a - b).max() / abs(b).max():.0e} (relative)')


def identical(n=6, L=5, T=.7):
    M = Mixture([1, 1], [1, 1], [.6, .4], n, L, T=T); X = AxisymOperator(n, L, T)
    F = np.random.default_rng(1).normal(size=(2, n * L)) * .1; F[:, 0] = M.n_dens
    a, b = M(F).sum(0), X(F.sum(0).reshape(n, L)).ravel()
    print(f'3. identical species: sum of the two equations against one species for the sum {abs(a - b).max() / abs(b).max():.0e}')


def conservation(n=6, L=5):
    print('4. conservation:')
    for mu, Z in (((1, 1), (1, 1)), ((1, 4), (1, 1)), ((1, 25), (1, 2))):
        for exact in (False, True):
            M = Mixture(mu, Z, [1, 1], n, L, T=.5, exact=exact)
            F = np.random.default_rng(2).normal(size=(2, n * L)) * .1; F[:, 0] = 1
            dF = M(F); mom, en = M.totals(dF)
            scale = max(abs(M.K[a, b] * M.P[a][b]).max() for a in range(2) for b in range(2)) * .01
            if not exact:
                print(f'   mu = {mu}, Z = {Z}: rows of the invariants before: {M.residual:.0e} (relative)')
            print(f'      {"made exact" if exact else "as computed"}: d/dt of mass {abs(dF[:, 0]).max():.0e}, '
                  f'momentum {abs(mom):.0e}, energy {abs(en):.0e} (against {scale:.0e})')


def equilibrium(n=6, L=5):
    print('5. equilibrium, |B(E, E)| / |B(F, F)| for random F:')
    for mu, T in (((1, 1), .5), ((1, 4), .5), ((1, 25), .3)):
        M = Mixture(mu, [1, 1], [.7, 1.3], n, L, T=T); E = M.equilibrium()
        F = np.random.default_rng(3).normal(size=E.shape) * .1 + E
        ref = abs(M(F)).max()
        good = abs(M(E)).max() / ref
        W = Mixture(mu, [1, 1], [.7, 1.3], n, L, T=T, assemble=False)                  # theta_2 off by 30%
        W.theta = W.theta * np.array([1, 1.3]); W.X = [AxisymOperator(n, L, t) for t in W.theta]
        W.P, W.R = [[None] * 2 for _ in range(2)], [[None] * 2 for _ in range(2)]
        for a in range(2):
            for b in range(2):
                W.P[a][b], W.R[b][a] = halves(W.X[a], W.X[b])
        bad = abs(W(E)).max() / ref
        print(f'   mu = {mu}, T = {T}: theta_a = T / mu_a {good:.0e}; theta_2 30% off {bad:.0e}')


def linear(n=6, L=5):
    print('6. linearised operator about the end state:')
    for mu, dens in (((1, 1), (1, 1)), ((1, 4), (.5, 1.5)), ((1, 25), (1, 1))):
        M = Mixture(mu, [1, 1], dens, n, L, T=.5)
        D = M.linear(); s = np.repeat(np.sqrt(M.n_dens), n * L); Dt = D / s[:, None] * s[None, :]
        lam = np.linalg.eigvalsh((Dt + Dt.T) / 2)
        a = np.sort(abs(lam)) / lam.max()
        print(f'   mu = {mu}, n = {dens}: asymmetry {abs(Dt - Dt.T).max() / abs(Dt).max():.0e} (relative); smallest eigenvalue '
              f'{lam.min() / lam.max():.0e}; four zero modes (2 masses, p_z, energy): {a[3]:.0e}, then {a[4]:.0e} (relative to the largest)')


if __name__ == '__main__':
    t = time.time()
    cross(); one(); identical(); conservation(); equilibrium(); linear()
    print(f'total {time.time() - t:.0f} s')
