"""Finding F1 of paper/audit.md at the sizes of the runs: what the radial nodes n_x = n + 36 (the default until 2026-12-22) and 2 n + 40 (the default now) lose, against 3 n + 60.
Run: python3 paper/audit/radial_nodes.py    (~45 s, 4 processes) -> radial_nodes.csv. Relative to the largest entry of each array.

beams: the whole tensor T, the linearised operator D, and Q(f0, f0) for two equal Juttner beams (+-u, temperature tb).
blocks: single blocks (l_i, l_s, l_r) of larger operators, all k and k < n / 2 only."""
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1'); os.environ.setdefault('OMP_NUM_THREADS', '1')
import csv  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parents[1]))
from juttner import layers  # noqa: E402
from juttner.axisym import AxisymOperator  # noqa: E402

rel = lambda a, b: f'{abs(a - b).max() / abs(b).max():.0e}'


def beams(th, n, L, u, tb):
    X = AxisymOperator(n, L, th, assemble=False); U0 = np.sqrt(1 + u * u)
    f = X.project(lambda r, mu: np.logaddexp(*[-(U0 * np.sqrt(1 + r * r) - s * u * r * mu - 1) / tb for s in (1, -1)]) + (np.sqrt(1 + r * r) - 1) / th); f = (f / f[0, 0]).ravel()

    def outputs(n_x):
        T = layers.assemble(X, n_x); return T, -(T[:, 0] + T[:, :, 0]), np.einsum('isr,s,r->i', T, f, f, optimize=True)
    ref = outputs(3 * n + 60); name = f'beams u={u:g} tb={tb:g}'
    return [(name, th, n, L, k, what, rel(a, b)) for k in (n + 36, 2 * n + 40) for what, a, b in zip(('T', 'D', 'Q(f0,f0)'), outputs(k), ref)]


def blocks(th, n, L):
    X = AxisymOperator(n, L, th, assemble=False); R = {k: layers.parts(X, X, k) for k in (n + 36, 2 * n + 40, 3 * n + 60)}; out = []; h = slice(n // 2)
    for t in ((0, 0, 0), (2, 1, 1), (L // 2, L // 2, 2 * (L // 4)), (L - 1, L - 1, 2 * ((L - 1) // 2))):
        J = {k: np.subtract(*r(*t)) for k, r in R.items()}; ref = J[3 * n + 60]
        out += [(f'block {t}', th, n, L, k, what, rel(J[k][s, s, s], ref[s, s, s])) for k in (n + 36, 2 * n + 40) for what, s in (('all k', slice(n)), ('k < n/2', h))]
    return out


JOBS = [(beams, (.80482, 14, 12, 1., .4)), (beams, (.685, 18, 10, 1.2, .25)), (blocks, (.685, 32, 32)), (blocks, (.8, 24, 32)), (blocks, (.1, 24, 16)), (blocks, (3., 16, 8))]


def job(j):
    return j[0](*j[1])


if __name__ == '__main__':
    with ProcessPoolExecutor(4, mp_context=get_context('spawn')) as pool:
        rows = [r for part in pool.map(job, JOBS) for r in part]
    with open(HERE / 'radial_nodes.csv', 'w', newline='') as out:
        csv.writer(out).writerows([('case', 'theta', 'n', 'L', 'n_x', 'what', 'error'), *rows])
    print(*(' '.join(map(str, r)) for r in rows), sep='\n')
