"""Does the relativistic operator have a spectral gap? The slowest decay rates of the linearised round operator (l = 0), theta = 1,
against the number of radial functions, next to the Coulomb operator with the same code.
Run: python3 gap.py   (about 1 min)   ->  gap.csv"""
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parents[1]))
from juttner.plotting import write
from juttner.round import RoundOperator

rates = lambda X: np.sort(np.linalg.eigvalsh((lambda D: (D + D.T) / 2)(X.linearized()))[2:])
rows = []
for n in (10, 20, 40, 80, 120):
    r, c = rates(RoundOperator(n, 'relativistic', 1.)), rates(RoundOperator(n, 'coulomb', 1.))
    rows.append((n, *np.r_[r, np.full(10, np.nan)][:10], c[0]))          # K+1 = 10 has only 8 rates: blanks
    print(f'K+1 = {n:3}: relativistic, the ten slowest {np.round(r[:10], 5)};  Coulomb, the slowest {c[0]:.5f}', flush=True)
write(HERE / 'gap.csv', ['K1', *[f'rel_{j}' for j in range(10)], 'coulomb_0'], rows)
