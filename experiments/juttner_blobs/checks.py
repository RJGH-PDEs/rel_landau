"""Checks of the 3D operator (juttner/full.py), the numbers quoted in README.md. Run: python3 checks.py  (about a minute on 10 cores).

1. Small operator (K+1 = 6, L+1 = 5): the m = 0 block equals the axisymmetric operator; m = 0 data give no m != 0 output; Q(w, w) = 0;
   the rows of the invariants are 0; the moments of a Jüttner drifting in a general direction match the closed form.
2. Rotation (K+1 = L+1 = 10): two beams along x evolved with the 3D operator (all m) against the same beams along z evolved with the
   axisymmetric operator, rotated. The operator commutes with rotations, so the two agree up to the angular projection."""
import sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parents[1])); sys.path.insert(0, str(HERE))
from juttner.evolve import evolve
from juttner.axisym import AxisymOperator
from juttner.full import FullOperator
from run import h, log_juttner


def small():
    n, L, th = 6, 5, .8
    t = time.time(); X = FullOperator(n, L, th); print(f'K+1 = {n}, L+1 = {L}: build {time.time() - t:.1f} s; invariant rows before set to 0: {X.residual:.0e}')
    rng = np.random.default_rng(0)
    f = np.zeros((n, L * L)); cols0 = [l * l + l for l in range(L)]; f[:, cols0] = rng.standard_normal((n, L))
    q3 = X(f); qa = AxisymOperator(n, L, th)(f[:, cols0])                   # X keeps only its blocks: the dense m = 0 operator apart
    print(f'  m = 0 data: against the axisymmetric operator {abs(q3[:, cols0] - qa).max() / abs(qa).max():.0e} (relative); '
          f'output at m != 0: {abs(np.delete(q3, cols0, 1)).max():.0e}')
    w = np.zeros((n, L * L)); w[0, 0] = 1; Qg = X(rng.standard_normal((n, L * L)))
    print(f'  Q(w, w): {abs(X(w)).max():.0e}; rows of the invariants for random data: {max(abs(Qg[0, :4]).max(), abs(Qg[1, 0])):.0e}')
    U, tb = np.array([.3, -.2, .25]), .7; U0 = np.sqrt(1 + U @ U)
    c = X.grid.project(lambda p: log_juttner(p, U, tb) + (np.sqrt(1 + (p * p).sum(-1)) - 1) / th + np.log(X.axi.Z))
    M, P, E = X.moments(c)
    print(f'  Jüttner drifting with U = {U}, theta = {tb}: mass {M - 1:.0e}, momentum {abs(P - h(tb) * U).max():.0e}, '
          f'energy {E - (h(tb) * U0 - tb / U0):.0e} (against the closed form)')


def rotation():
    n, L, th = 10, 10, .80482
    t = time.time(); X = FullOperator(n, L, th); print(f'K+1 = L+1 = {n} ({n * L * L} functions): build {time.time() - t:.0f} s', flush=True)
    logw = lambda p: -(np.sqrt(1 + (p * p).sum(-1)) - 1) / th - np.log(X.axi.Z)
    beams = lambda e: (lambda p: np.logaddexp(np.log(.5) + log_juttner(p, e, .4), np.log(.5) + log_juttner(p, -np.asarray(e), .4)) - logw(p))
    T = np.r_[0, .5, 2, 8, 30]
    g3 = evolve(X, X.grid.project(beams([1., 0, 0])), T, scheme='etd')          # along x: all m
    A = AxisymOperator(n, L, th)                                                # along z: m = 0 (dense; X keeps only its blocks)
    ga = evolve(A, A.project(lambda r, mu: beams([0, 0, 1.])(np.stack([r * np.sqrt(1 - mu**2), 0 * r * mu, r * mu], -1))), T, scheme='etd')
    G = X.grid; P = G.points(); r = np.sqrt((P * P).sum(-1))
    for j, s in enumerate(T):
        h3, ha = G.ratio(g3[j]), A.ratio_at(ga[j], r, P[..., 0] / r)            # x in the 3D run is z in the axisymmetric one
        print(f'  t = {s:4g}: 3D along x against axisymmetric along z, rotated: {np.sqrt(G.mean((h3 - ha)**2) / G.mean(ha**2)):.0e} (relative)')


if __name__ == '__main__':
    small(); rotation()
