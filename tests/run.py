"""The regression net: golden outputs (tests/golden.py) and structural checks (tests/checks.py), with pass / fail.

    python3 tests/run.py               all of them (well under 2 min)
    python3 tests/run.py full spitzer  only these cases or checks
    python3 tests/run.py -v            every measured value, not only the worst of each case

Independent cases run at the same time, in at most 4 processes with one BLAS thread each. Exit status 1 if anything fails."""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

for v in ('VECLIB_MAXIMUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(v, '1')                                       # before numpy is imported, here and in the workers
sys.path.insert(0, str(Path(__file__).resolve().parent))

GOLDEN_BOUND = 1e-13                                                    # relative to the largest entry of each array
ORDER = ('builders', 'axisym_quadrature', 'species_cross', 'species_cross_cold', 'rotation', 'spitzer', 'species_structure')    # the longest first


def job(kind, name):
    import checks
    import golden
    t = time.time()
    try:
        rows = [(k, v, GOLDEN_BOUND) for k, v in golden.compare(name)] if kind == 'golden' else checks.CHECKS[name]()
        error = None
    except Exception as e:                                              # reported as a failure, the other cases go on
        rows, error = [], f'{type(e).__name__}: {e}'
    return kind, name, rows, error, time.time() - t


def main():
    import checks
    import golden
    names = [a for a in sys.argv[1:] if a != '-v']; verbose = '-v' in sys.argv
    jobs = [('golden', n) for n in golden.CASES] + [('check', n) for n in checks.CHECKS]
    if unknown := set(names) - {n for _, n in jobs}:
        sys.exit(f'unknown: {sorted(unknown)}; there are {[n for _, n in jobs]}')
    jobs = sorted((j for j in jobs if not names or j[1] in names), key=lambda j: ORDER.index(j[1]) if j[1] in ORDER else len(ORDER))
    t, failed = time.time(), 0
    with ProcessPoolExecutor(min(4, os.cpu_count(), len(jobs)), mp_context=get_context('spawn')) as pool:
        for kind, name, rows, error, seconds in pool.map(job, *zip(*jobs)):
            bad = [r for r in rows if not r[1] <= r[2]]                 # not <=: a nan fails
            ok = not bad and not error and rows; failed += not ok
            worst = max(rows, key=lambda r: r[1] / r[2], default=None)
            print(f'{"pass" if ok else "FAIL"}  {kind:6s} {name:18s} {seconds:5.1f} s   '
                  + (error or f'{len(rows)} values; nearest to its bound: {worst[0]}: {worst[1]:.1e} (bound {worst[2]:.0e})'), flush=True)
            for what, value, bound in rows if verbose else bad:
                print(f'          {"" if value <= bound else "FAIL "}{what}: {value:.1e} (bound {bound:.0e})')
    print(f'{len(jobs) - failed} of {len(jobs)} passed, {time.time() - t:.0f} s'); return int(failed > 0)


if __name__ == '__main__':
    sys.exit(main())
