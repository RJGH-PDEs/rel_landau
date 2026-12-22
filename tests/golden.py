"""Golden outputs of the solver: small operators, evaluations and runs, saved in tests/golden/*.npz, to compare with after any refactor.

The inputs are closed formulas (no random numbers), so the files depend on the code alone. Only public interfaces are used, so that the
internals of juttner/ can change. tests/run.py makes the comparison.

Rewrite the files only when a change of the numbers is intended and explained in the commit:
    python3 tests/golden.py write [case ...]        (no case: all of them)"""
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent))
from juttner.axisym import AxisymOperator  # noqa: E402
from juttner.diagnostics import entropy  # noqa: E402
from juttner.evolve import evolve, perturbation  # noqa: E402
from juttner.full import FullOperator  # noqa: E402
from juttner.round import RoundOperator  # noqa: E402
from juttner.species import Mixture  # noqa: E402

FOLDER = HERE / 'golden'
TIMES = np.array([0, .1, .5, 2.])


def data(*shape):
    """A fixed, structureless array with entries in [-1, 1]."""
    return np.cos(1 + 1.7 * np.arange(np.prod(shape))**1.5).reshape(shape)


def round_operator():
    out = {}
    for kind, th in (('relativistic', .5), ('relativistic', 2.), ('coulomb', 1.)):
        X, name = RoundOperator(8, kind, th), f'{kind}_{th:g}_'
        f = data(8, 1); out[name + 'Q'] = X.Q; out[name + 'Qff'] = X(f); out[name + 'D'] = X.linearized()
    X = RoundOperator(8, 'relativistic', 1.)
    b = X.project(lambda r: -(np.sqrt(1 + r * r) - 1) * (1 / .8 - 1)); b = b / b[0, 0]
    g = evolve(X, b, TIMES); out['lawson_run'] = g; out['lawson_entropy'] = np.array(entropy(X.grid, g))
    return out


def drifting(theta, U=.3, tb=.7):
    """log(f / w), up to a constant, of a Juttner at tb with four-velocity U e_z; w the one at rest at theta."""
    return lambda r, mu: -(np.sqrt(1 + U * U) * (np.sqrt(1 + r * r) - 1) - U * r * mu) / tb + (np.sqrt(1 + r * r) - 1) / theta


def axisym(builder):
    n, L, th = 5, 4, .8
    X = AxisymOperator(n, L, th, builder=builder, workers=1); f = data(n, L)
    return X, {'T': X.T, 'Qff': X(f), 'Qfg': X(f, f[::-1])}


def axisym_layers():
    X, out = axisym('layers')
    b = X.project(drifting(X.theta)); b /= b[0, 0]
    g = evolve(X, b, TIMES, scheme='etd'); f = g.copy(); f[:, 0, 0] += 1
    r, mu = np.array([0, .3, 1., 4.]), np.array([1., -.5, .2, .9])
    out.update(start=b, etd_run=g, moments=np.array(X.moments(f)), entropy=np.array(entropy(X.grid, g)), ratio_at=X.ratio_at(f, r, mu),
               D=np.array([X.linearized(l) for l in range(X.L)]))
    return out


def axisym_quadrature():
    return axisym('quadrature')[1]


def full():
    n, L, th = 5, 4, .8
    X = FullOperator(n, L, th); f = data(n, L * L); U = np.array([.2, -.1, .25])
    b = X.grid.project(lambda p: -(np.sqrt(1 + U @ U) * np.sqrt(1 + (p * p).sum(-1)) - p @ U - 1) / .7 + (np.sqrt(1 + (p * p).sum(-1)) - 1) / th)
    b /= b[0, 0]
    g = evolve(X, b, TIMES, scheme='etd'); h = g.copy(); h[:, 0, 0] += 1
    p = np.array([[0, 0, 0], [.3, -.2, .5], [0, 0, -1.], [2., 1., -3.]])
    return {'Qff': X(f), 'Qfg': X(f, f[::-1]), 'D': np.array([X.linearized(l) for l in range(L)]), 'start': b, 'etd_run': g,
            'moments': np.concatenate([np.reshape(m, (len(TIMES), -1)) for m in X.moments(h)], 1),
            'entropy': np.array(entropy(X.grid, g)), 'ratio_at': X.ratio_at(h, p)}


def mixture():
    n, L = 5, 4; out = {}
    for name, mu, Z in (('4', 4., 1.), ('proton', 1836.15267, 2.)):
        M = Mixture([1, mu], [1, Z], [.7, 1.3], n, L, T0=(.4, .15))
        F = M.equilibrium() + .1 * data(2, n * L)
        rhs, D = M(F), M.linear().reshape(2, n * L, 2, n * L); out[name + '_T'] = np.array(M.T)
        for a in range(2):                                              # apart: the heavy species' entries are ~1 / mu of the light one's
            out[f'{name}_rhs{a}'] = rhs[a]; out.update({f'{name}_D{a}{b}': D[a, :, b] for b in range(2)})
        out[name + '_temperatures'] = M.temperatures(M.equilibrium())
    M = Mixture([1, 4], [1, 1], [1, 1], n, L, T0=(.4, .3))
    F = M.evolve(np.array([M.juttner(0, .4), M.juttner(1, .3)]), TIMES); S = F.transpose(1, 0, 2)
    out.update(run=F, run_totals=np.array(M.totals(S)), run_T=M.temperatures(S), run_entropy=M.entropy(S))
    return out


CASES = {c.__name__: c for c in (round_operator, axisym_layers, axisym_quadrature, full, mixture)}


def compare(name):
    """[(array, largest |new - golden| relative to max |golden|)] for one case."""
    new = CASES[name](); out = []
    with np.load(FOLDER / f'{name}.npz') as old:
        keys = set(old.files) - {'commit'}
        if keys != set(new):
            raise KeyError(f'{name}: arrays differ from the golden file: {sorted(keys ^ set(new))}')
        for k in sorted(keys):
            if old[k].shape != np.shape(new[k]):
                raise ValueError(f'{name}/{k}: shape {np.shape(new[k])}, golden {old[k].shape}')
            top = abs(old[k]).max()
            out.append((k, float(abs(new[k] - old[k]).max() / (top or 1))))
    return out


if __name__ == '__main__':
    if sys.argv[1:2] != ['write']:
        sys.exit(__doc__)
    git = lambda *a: subprocess.run(['git', *a], cwd=HERE, capture_output=True, text=True).stdout.strip()
    commit = git('rev-parse', '--short', 'HEAD') + ('+changes' if git('status', '--porcelain', '--', '../juttner') else '')
    for name in sys.argv[2:] or CASES:
        np.savez_compressed(FOLDER / f'{name}.npz', commit=commit, **CASES[name]()); print('wrote', name, 'at', commit)
