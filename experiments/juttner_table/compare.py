"""Compares table.py with the quadrature of juttner/layers.py: python3 experiments/juttner_table/compare.py  (at most 4 processes).

1. The coefficients, at the radial pairs that the solver uses.  2. The whole m = 0 tensor, and the time of each.
3. The tensor from the table against juttner/check.py (a quadrature in all the angles).
4. The golden outputs of tests/ (3D, species, time stepping, ...) recomputed with the table in place of `layer`."""
import io
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, redirect_stdout
from multiprocessing import get_context
from pathlib import Path

for v in ('VECLIB_MAXIMUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(v, '1')
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE), str(ROOT / 'tests')]
import numpy as np

import table
from juttner import layers
from juttner.axisym import AxisymOperator

old = layers.layer


@contextmanager
def use_table():
    """juttner.layers builds with the table inside this block (in memory only). Yields the list of calls, to be sure that it was used."""
    calls = []

    def new(*a, **k):
        calls.append(1); return table.layer(*a, **k)
    layers.layer = new
    try:
        yield calls
    finally:
        layers.layer = old


rel = lambda a, b: abs(a - b).max() / abs(b).max()


def coefficients():
    print('1. coefficients, all degrees nu < 2 L + 2. At each pair, the difference is relative to the largest coefficient (a) of all degrees,')
    print('   (b) of the same degree. (b) is large only where the coefficients are tiny, so their rounding shows: (c) is their size there, relative to (a).')
    for th, n, L in ((.1, 8, 8), (1., 8, 8), (10., 8, 8), (1., 8, 32)):
        X = AxisymOperator(n, L, th, assemble=False); rp, rq, _ = layers.pairs(X, X, 2 * n + 40)
        a, b = (np.array(f(rp, rq, 2 * L + 2)) for f in (table.layer, old))
        d, size = abs(a - b).max(0), abs(b).max(0); top = size.max(0); bad = d / size > 1e-8
        print(f'   theta {th:4g}, L {L:2d}, {len(rp)} pairs: (a) {(d / top).max():.1e}   (b) median {np.median(d / size):.1e}, above 1e-8 at '
              f'{100 * bad.mean():.1f}% of (nu, pair), where (c) <= {(size / top)[bad].max(initial=0):.1e}')


def tensors():
    print('2. tensor T, table against layers')
    for th, n, L in ((.1, 8, 8), (1., 8, 8), (10., 8, 8), (1., 6, 16)):
        X = AxisymOperator(n, L, th, assemble=False)
        t = time.time(); b = layers.assemble(X); tb = time.time() - t
        with use_table() as calls:
            t = time.time(); a = layers.assemble(X); ta = time.time() - t
        assert calls
        print(f'   theta {th:4g}, n {n}, L {L:2d}: {rel(a, b):.1e}   (table {ta:.1f} s, layers {tb:.1f} s)')
    X = AxisymOperator(8, 8, 1., assemble=False); rp, rq, _ = layers.pairs(X, X, 56)
    for name, f in (('table', table.layer), ('layers', old)):
        t = time.time(); f(rp, rq, 18); print(f'   coefficients alone, {name}: {time.time() - t:.2f} s')


def angles():
    with use_table() as calls:
        a = AxisymOperator(4, 4, 1.).T
    assert calls
    print(f"3. table against builder='quadrature', theta 1, n 4, L 4: {rel(a, AxisymOperator(4, 4, 1., builder='quadrature', workers=1).T):.1e}")


def golden_case(name):
    import golden
    before = max(v for _, v in golden.compare(name))
    with use_table() as calls:
        after = max(v for _, v in golden.compare(name))
    print(f'4. golden {name:18s} with `layer` as it is {before:.1e}, with the table ' + (f'{after:.1e}' if calls else '(does not call layer)'))


def job(f, *a):
    out = io.StringIO()
    with redirect_stdout(out):
        f(*a)
    return out.getvalue()


if __name__ == '__main__':
    import golden
    jobs = [(coefficients,), (tensors,), (angles,)] + [(golden_case, c) for c in golden.CASES]
    with ProcessPoolExecutor(min(4, os.cpu_count()), mp_context=get_context('spawn')) as pool:
        for r in [pool.submit(job, *j) for j in jobs]:
            print(r.result(), end='', flush=True)
