"""Is clear.py right, and how fast is it?   python3 experiments/juttner_table/speed.py [check|time]   (one process, one BLAS thread)

check: the tensor against juttner/layers.py and against the quadrature in all the angles; the golden outputs of tests/ rebuilt with it.
time:  setup (once) and seconds per block (l_i, l_s, l_j), on a random sample of blocks, best of 3; the total is setup + blocks x time."""
import os
import sys
import time
from pathlib import Path

for v in ('VECLIB_MAXIMUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(v, '1')
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(ROOT), str(HERE), str(ROOT / 'tests')]
import numpy as np

import clear
import table
from juttner import layers
from juttner.axisym import AxisymOperator
from juttner.harmonics import triples

old_parts, old_layer = layers.parts, layers.layer
rel = lambda a, b: abs(a - b).max() / abs(b).max()


def check():
    import golden
    calls = []

    def new(Xp, Xq, *a):
        if Xp is not Xq:
            return old_parts(Xp, Xq, *a)
        calls.append(1); return clear.parts(Xp, Xq, *a)

    def build(X, parts):
        layers.parts = parts
        try:
            return layers.assemble(X)
        finally:
            layers.parts = old_parts
    for n, L, theta in ((8, 8, .1), (8, 8, 1.), (8, 8, 10.), (6, 16, 1.), (5, 3, 1.), (3, 2, 1.)):
        X = AxisymOperator(n, L, theta, assemble=False)
        print(f'n {n}, L {L:2d}, theta {theta:4g}: against layers.py {rel(build(X, new), build(X, old_parts)):.1e}', flush=True)
    X = AxisymOperator(4, 4, 1., builder='quadrature', workers=1)
    layers.parts = new
    try:
        print(f'n 4, L 4: against the quadrature in all the angles {rel(AxisymOperator(4, 4, 1.).Q, X.Q):.1e}')
        for name in ('axisym_layers', 'full'):
            calls.clear(); v = max(v for _, v in golden.compare(name)); assert calls
            print(f'golden {name}: {v:.1e} (bound 1e-13)', flush=True)
    finally:
        layers.parts = old_parts


def timing():
    def with_table(X, Y):
        layers.layer = table.layer
        try:
            return old_parts(X, Y)
        finally:
            layers.layer = old_layer
    builders = (('layers.py', old_parts), ('layers.py + table', with_table), ('clear, all degrees', lambda X, Y: clear.parts(X, Y, every=True)),
                ('clear', clear.parts))
    rng = np.random.default_rng(0)
    for n, L, size in ((8, 8, 60), (6, 16, 60), (16, 16, 24), (24, 32, 12)):
        X = AxisymOperator(n, L, 1., assemble=False); every = list(triples(L)); pick = [every[i] for i in rng.choice(len(every), size, replace=False)]
        print(f'n {n}, L {L} ({n * L} functions), {len(every)} blocks')
        for name, build in builders:
            t = time.perf_counter(); raw = build(X, X); setup = time.perf_counter() - t; best = np.inf
            for lt in pick:
                raw(*lt)                                                       # fill the caches
            for _ in range(3):
                t = time.perf_counter()
                for lt in pick:
                    a, b = raw(*lt); a - b
                best = min(best, (time.perf_counter() - t) / size)
            print(f'   {name:20s} setup {setup:5.2f} s, block {1e3 * best:6.2f} ms, total {setup + best * len(every):6.1f} s', flush=True)
            del raw


if __name__ == '__main__':
    what = sys.argv[1:] or ['check', 'time']
    if 'check' in what:
        check()
    if 'time' in what:
        timing()
