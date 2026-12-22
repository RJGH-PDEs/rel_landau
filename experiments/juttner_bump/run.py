"""Bump on tail: a Juttner bulk at rest (90% of the mass, theta 0.5) and a beam along +z (10%, four-velocity u_b, theta 0.2),
relaxing under the relativistic Landau operator (axisymmetric, juttner/axisym.py). Units m = c = 1.

The run itself is experiments/juttner_beams/run.py (same checks, same figures); only the data and the output folder change. The basis
is the Juttner at rest at the equilibrium temperature theta_eq. The end state drifts slowly (the beam carries little mass).

Run: python3 run.py [u1|u2]   ->  <case>.npz, <case>_2d.png, <case>_relaxation.png, and the checks printed.
Why not u_b = 4: see README.md (f0 is not in the space at theta_eq, and not resolved at any basis temperature tried)."""
import importlib.util, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CASES = {'u1': ([(.9, 0., .5), (.1, 1., .2)], ((14, 16), (18, 24), (24, 32))),
         'u2': ([(.9, 0., .5), (.1, 2., .2)], ((14, 16), (18, 24), (24, 32)))}
CASE = sys.argv[1] if len(sys.argv) > 1 else 'u1'


def beams_module():
    argv, sys.argv = sys.argv, sys.argv[:1]                              # the beams script reads its case from argv: give it none
    spec = importlib.util.spec_from_file_location('juttner_beams_run', HERE.parent / 'juttner_beams' / 'run.py')
    B = importlib.util.module_from_spec(spec); spec.loader.exec_module(B); sys.argv = argv
    return B


if __name__ == '__main__':
    B = beams_module()
    B.HERE, B.CASE, (B.BEAMS, B.SIZES) = HERE, CASE, CASES[CASE]
    B.THETA = B.equilibrium(B.BEAMS)[1]
    B.main()
