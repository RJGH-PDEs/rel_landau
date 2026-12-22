"""
Compare collision tensor entries between exact relativistic energy sqrt(1+r^2)
and the conservative polynomial approximation E_h = a0 + a2*r^2 + a4*r^4.

Run from src/:   python energy_compare.py
"""

import pickle
import sympy as sp

from quadrature import load_quad
from integrand import pieces
from landau import operator
from kern import kernel

def compute_entry(select, energy, rel, quad):
    sym_kern = kernel(energy, verbose=False, rel=rel)
    k, f, g, test = pieces(select, sym_kern)
    return operator(k, f, g, test, quad)

def main():
    r   = sp.symbols('r')
    rel = True

    exact_energy = sp.sqrt(1 + r**2)
    with open('../cheby/eh.pkl', 'rb') as f:
        cons_energy = pickle.load(f)

    quad = load_quad()
    print(f"quadrature points: {len(quad)}")
    print(f"conservative energy: {cons_energy}")
    print()

    import sys
    sys.path.insert(0, '.')
    from parallel import create_param_iterable
    all_sparse = create_param_iterable(3, rel=True, sparse=True)
    # sample every 100th entry
    selects = all_sparse[::100]
    print(f"testing {len(selects)} entries from the sparse set")
    print()

    NOISE_THRESH = 1e-10  # skip entries where |exact| < this

    errors = []
    skipped = 0
    print(f"{'select':<45}  {'exact':>14}  {'cons':>14}  {'rel err':>9}")
    print("-" * 90)
    for sel in selects:
        v_exact = compute_entry(sel, exact_energy, rel, quad)
        v_cons  = compute_entry(sel, cons_energy,  rel, quad)
        if abs(v_exact) < NOISE_THRESH:
            skipped += 1
            continue
        err = abs(v_cons - v_exact) / abs(v_exact)
        errors.append(err)
        print(f"{str(sel):<45}  {v_exact:>14.6e}  {v_cons:>14.6e}  {err:>9.3e}")

    import numpy as np
    errors = np.array(errors)
    print()
    print(f"skipped {skipped} near-zero entries (|exact| < {NOISE_THRESH})")
    print(f"nonzero entries: {len(errors)}")
    print(f"  max rel err:  {errors.max():.3e}")
    print(f"  mean rel err: {errors.mean():.3e}")
    print(f"  median:       {np.median(errors):.3e}")

if __name__ == "__main__":
    main()
