"""Ties paper/main.tex to the code and to the data.

    python3 paper/check.py          checks (instant); exit status 1 if anything fails
    python3 paper/check.py write    writes numbers.tex first
    then: cd paper && latexmk -pdf main

1. every function named in a margin note (\\impl) exists in juttner/, and every check in tests/ or paper/audit/; the saved values of the audit checks pass;
2. every labelled equation has a margin note, with code or a check;
3. numbers.tex is what the data files give, every \\val{key} exists, and none is unused;
4. no measured number is typed by hand (powers of ten with a negative exponent are allowed only in the list TYPED).
It does not check that an equation is right: the checks in the margin and paper/audit.md do."""
import csv
import importlib
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(ROOT / 'tests'), str(HERE / 'audit')]
TYPED = ['down to $|\\bp-\\bq|/|\\bp|=10^{-8}$']                          # inputs of a check, not results

AUDIT = {  # key: (check, start of the description, in audit/results.csv)
    'kernel': ('kernel_code', 'relativistic kernel against 60'), 'rotation': ('rotations', 'Q(R f) = R Q(f)'), 'vsh': ('vector_harmonics', 'L[V], L[W], L[X]'),
    'hotdefault': ('default_nodes', 'F1: theta = 10, K+1 = 6: n_x = 2 n + 40'), 'hotmany': ('radial_rule_hot', 'theta = 10, (K+1'),
    'radialunit': ('radial_rule_unit', 'theta = 1, (K+1'), 'radialcold': ('radial_rule_cold', 'theta = 0.01, (K+1'),
    'sinhhigh': ('angular_nodes', 'F9: L = 32: 121 nodes'), 'closed1': ('closed_forms', 'l = 1'), 'closed2': ('closed_forms', 'l = 2'), 'closed0': ('closed_forms', 'l = 0')}
WORST = {'mass': ('basis_properties', 'mass matrix'), 'recurrence': ('recurrence_', 'a_k, b_k against 110'), 'asymmetry': ('linearised', 'asymmetry of D'),
         'sinh': ('node_counts', '121 (default)')}                       # the largest over several rows


def rows(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def tex(v, digits=1):
    """0.1 -> $0.1$, 9.86e-05 -> $9.9\\times10^{-5}$."""
    v = float(v)
    if v == 0:
        return '$0$'
    if 1e-2 <= abs(v) < 1e3:
        return f'${v:.3g}$'
    m, e = f'{v:.{digits}e}'.split('e'); return f'${m}\\times10^{{{int(e)}}}$'


def numbers():
    out, audit = {}, rows(HERE / 'audit' / 'results.csv')
    for key, (check, start) in AUDIT.items():
        (r,) = [r for r in audit if r['check'] == check and r['what'].startswith(start)]; out[key] = tex(r['value'])
    for key, (check, part) in WORST.items():
        out[key] = tex(max(float(r['value']) for r in audit if r['check'].startswith(check) and part in r['what']))
    source = (ROOT / 'tests' / 'checks.py').read_text()                 # bounds of the tests: their values are not saved
    for key, what in (('buildersbound', 'layers against quadrature: T'), ('coulombbound', 'Coulomb kernel: decay rates against the Coulomb paper')):
        line = next(x for x in source.splitlines() if what in x); bound = re.search(re.escape(what) + r"'.*?, (1e-\d+)\)", line).group(1)
        out[key] = f'$10^{{{int(bound[2:])}}}$'
    B = rows(HERE / 'data' / 'beams.csv'); X, = rows(HERE / 'data' / 'beams_exact.csv'); big = lambda k: max(float(r[k]) for r in B)
    for r in B:
        out.update({f'{a}.{r["n"]}': tex(r[k]) for a, k in (('f0', 'f0_error'), ('end', 'dist_end'), ('proj', 'end_projection'), ('neg', 'negative'), ('dt', 'time_error'))})
    out.update(Uend=f'{float(X["U_end"]):.5f}', thetaend=f'{float(X["theta_end"]):.5f}', momerr=tex(big('moments_error')), drift=tex(big('moments_drift')), Qend=tex(big('Q_end')),
               dtmax=tex(big('time_error')), Hstart=f'${float(B[-1]["H_start"]):.4f}$', Hend=f'${float(B[-1]["H_end"]):.4f}$', Hrise=tex(big('H_rise')), build=f'{float(B[-1]["build_s"]):.0f}')
    out['gap'] = f'{float(rows(ROOT / "experiments" / "juttner_relaxation" / "gap.csv")[-1]["rel_0"]):.5f}'
    return '% written by paper/check.py write: do not edit\n' + ''.join(f'\\defval{{{k}}}{{{v}}}\n' for k, v in out.items()), set(out)


def exists(name):
    module, *path = name.split('.')
    try:
        obj = importlib.import_module(f'juttner.{module}')
        for p in path:
            obj = getattr(obj, p)
        return bool(path)
    except (ImportError, AttributeError):
        return False


def main():
    text = re.sub(r'(?<!\\)%.*', '', (HERE / 'main.tex').read_text()); body = text[text.index('\\begin{document}'):]; bad = []
    want, keys = numbers(); target = HERE / 'numbers.tex'
    if sys.argv[1:] == ['write']:
        target.write_text(want)
    if not target.exists() or target.read_text() != want:
        bad.append('numbers.tex is not what the data give: python3 paper/check.py write')
    used = set(re.findall(r'\\val\{([^}]*)\}', body)); bad += [f'no value {k}' for k in used - keys] + [f'value {k} is never used' for k in keys - used]
    import checks
    import golden
    audit = {f: importlib.import_module(f).CHECKS for f in ('tensor', 'basis', 'symbolic')}
    known = {'tests:' + n for n in [*checks.CHECKS, *golden.CASES]} | {'audit:' + n for c in audit.values() for n in c} | {'experiment.py'}
    notes = re.findall(r'\\impl(?:\[([^\]]*)\])?\{([^}]*)\}\{([^}]*)\}', body); split = lambda s: [x for x in s.split(',') if x]
    code = {c for _, a, _ in notes for c in split(a)}; tested = {c for *_, b in notes for c in split(b)}
    bad += [f'juttner has no {c}' for c in sorted(code) if not exists(c)] + [f'no check {c}' for c in sorted(tested - known)]
    for r in rows(HERE / 'audit' / 'results.csv'):
        if 'audit:' + r['check'] in tested and not float(r['value']) <= float(r['bound']):
            bad.append(f'audit check {r["check"]} fails: {r["what"]}')
    labels = re.findall(r'\\label\{(eq:[^}]*)\}', body); noted = {l for l, a, b in notes if a or b}
    bad += [f'equation {l} has no margin note' for l in labels if l not in noted] + [f'margin note for {l}, which does not exist' for l in noted - set(labels) - {''}]
    for t in TYPED:
        assert t in body, t; body = body.replace(t, '')
    bad += [f'typed by hand: ...{body[max(0, m.start() - 40):m.end()]!r}' for m in re.finditer(r'10\^\{-\d+\}|\d[eE]-\d', body)]
    print(*('FAIL  ' + b for b in bad), sep='\n', end='\n' if bad else '')
    print(f'{len(labels)} equations, {len(code)} functions, {len(tested)} checks, {len(keys)} numbers: {len(bad)} problems'); return int(bool(bad))


if __name__ == '__main__':
    sys.exit(main())
