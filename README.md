# A Jüttner-weighted Petrov-Galerkin method for the relativistic Landau equation

A spectral solver for the nonlinear, space-homogeneous relativistic Landau (Beliaev-Budker) equation. The trial functions are the
relativistic equilibrium (the Jüttner distribution) times polynomials in the energy γ and solid harmonics; the test functions are the same
without the weight. Since 1, **p** and γ are test functions, mass, momentum and energy are conserved exactly with the true kernel, and the
equilibrium is a steady state.

## Layout

| Folder | What |
|---|---|
| `juttner/` | the solver |
| `tests/` | the regression net: golden outputs and structural checks |
| `paper/` | `main.tex`: the reading draft, every derivation with the function and the check in the margin; `experiment.py`: its experiment; `check.py`: ties the text to the code and the data; `audit.md` and `audit/`: the audit of the mathematics |
| `experiments/` | exploratory runs, one folder each, with a README (question, answer, checks, figures) |
| `docs/notes/` | the method note (`juttner_note`) and the several-species note (`juttner_species`), LaTeX |
| `docs/history/` | the original proposal and first literature search |
| `legacy/` | the earlier Gaussian-weight pipeline, frozen; see its README |

| Module of `juttner/` | What |
|---|---|
| `harmonics.py` | Legendre functions, spherical harmonics, selection rules, Gaunt coefficients |
| `round.py` | the radial basis, the kernel, the quadrature rules; the operator for round data (l = 0) |
| `axisym.py` | axisymmetric data (m = 0, any l) |
| `layers.py` | the fast builder of the m = 0 tensor (vector spherical harmonics, 1D angular integrals) |
| `check.py` | the slow builder of the same tensor (all the angles), the independent check |
| `full.py` | general 3D data (all l, m): the m = 0 tensor times Gaunt coefficients |
| `species.py` | several species, axisymmetric |
| `evolve.py` | time stepping: ETDRK4 (`scheme='etd'`) or RK4 with an integrating factor |
| `units.py` | what 1 means: momentum, temperature, density, time; conversion to eV and seconds |
| `diagnostics.py`, `plotting.py` | relative entropy and the grids for it; figures |

## Running

Python 3 with `numpy`, `scipy` and `matplotlib` (`requirements.txt` has the versions used; `paper/audit` also needs `sympy` and `mpmath`). Scripts run from any folder.

```bash
python3 tests/run.py                               # all the checks, ~40 s, at most 4 processes
python3 experiments/juttner_relaxation/run.py      # round data, a few seconds
python3 experiments/juttner_beams/run.py mild      # two beams, axisymmetric
```

```python
import numpy as np
from juttner.axisym import AxisymOperator
from juttner.evolve import evolve

X = AxisymOperator(8, 6, theta=.8)                 # 8 radial functions, degrees l < 6, basis temperature 0.8 (units m = c = 1)
f0 = np.zeros((8, 6)); f0[0, 0] = 1; f0[1, 2] = .1  # coefficients f[k, l]; f = w is f[0, 0] = 1
g = evolve(X, f0, np.array([0, 1., 10.]), scheme='etd')   # f - w at each time
```

The project is being cleaned up and audited for publication. Tag `pre-cleanup-2026-12-22` holds the repository before the reorganisation.
