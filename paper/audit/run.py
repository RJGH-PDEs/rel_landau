"""The checks behind paper/audit.md, with pass / fail.

    python3 paper/audit/run.py                all of them (under a minute)
    python3 paper/audit/run.py rotations ...  only these
    python3 paper/audit/run.py --save         also write every measured value to paper/audit/results.csv

At most 4 processes, one BLAS thread each. Exit status 1 if anything fails. tests/run.py is separate: it guards the code against changes,
these scripts check the mathematics against formulas and quadratures that the code does not use."""
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

for v in ('VECLIB_MAXIMUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(v, '1')                                       # before numpy is imported, here and in the workers
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
FILES = ('tensor', 'basis', 'symbolic')                                 # the longest first


def job(file, name):
    t = time.time()
    try:
        rows, error = __import__(file).CHECKS[name](), None
    except Exception as e:                                              # reported as a failure, the others go on
        rows, error = [], f'{type(e).__name__}: {e}'
    return file, name, rows, error, time.time() - t


def main():
    names = [a for a in sys.argv[1:] if a != '--save']; save = '--save' in sys.argv
    if save and names:
        sys.exit('--save writes the whole table: run it without names')
    jobs = [(f, n) for f in FILES for n in __import__(f).CHECKS]
    if unknown := set(names) - {n for _, n in jobs}:
        sys.exit(f'unknown: {sorted(unknown)}; there are {[n for _, n in jobs]}')
    jobs = [j for j in jobs if not names or j[1] in names]; t, failed, table = time.time(), 0, []
    with ProcessPoolExecutor(min(4, os.cpu_count(), len(jobs)), mp_context=get_context('spawn')) as pool:
        for file, name, rows, error, seconds in pool.map(job, *zip(*jobs)):
            ok = rows and not error and all(v <= b for _, v, b in rows); failed += not ok      # a nan fails
            print(f'{"pass" if ok else "FAIL"}  {name}  ({file}.py, {seconds:.1f} s) {error or ""}', flush=True)
            for what, value, bound in rows:
                print(f'        {"" if value <= bound else "FAIL "}{value:.1e}  (bound {bound:.0e})  {what}'); table.append((file, name, what, f'{value:.1e}', f'{bound:.0e}'))
    if save and not failed:
        with open(HERE / 'results.csv', 'w', newline='') as out:
            csv.writer(out).writerows([('file', 'check', 'what', 'value', 'bound'), *table])
    print(f'{len(jobs) - failed} of {len(jobs)} passed, {time.time() - t:.0f} s'); return int(failed > 0)


if __name__ == '__main__':
    sys.exit(main())
