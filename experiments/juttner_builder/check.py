"""The two builders of the m = 0 tensor (juttner/axisym.py): 'layers' (juttner/layers.py, the default) against 'quadrature' (all the
angles, the independent check), and the time of 'layers' at larger sizes. README.md has the results.

Run: python3 check.py [big]   (~1 min; with big also N = 432 and 768: ~4 min more and ~4 GB)"""
import resource, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from juttner.axisym import AxisymOperator

if __name__ == '__main__':
    print('size              quadrature (6 workers)   layers    |T_layers - T_quadrature| / max|T|   invariant rows before zeroing')
    for n, L, th in ((6, 5, .5), (8, 6, 1.), (10, 8, .3), (12, 10, .8)):
        t = time.time(); A = AxisymOperator(n, L, th, builder='quadrature', workers=6); ta = time.time() - t
        t = time.time(); B = AxisymOperator(n, L, th); tb = time.time() - t
        print(f'K+1={n:2d} L={L:2d} th={th}:  {ta:6.1f} s                {tb:5.2f} s   {abs(A.T - B.T).max() / abs(A.T).max():.1e}'
              f'                             {A.residual:.0e} / {B.residual:.0e}', flush=True)
    for n, L in ((14, 16),) + (((18, 24), (24, 32)) if 'big' in sys.argv else ()):
        t = time.time(); B = AxisymOperator(n, L, .5); tb = time.time() - t
        print(f'layers alone, K+1={n} L={L} (N = {n * L}): {tb:.1f} s, peak memory so far '
              f'{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30:.2f} GB', flush=True); del B
