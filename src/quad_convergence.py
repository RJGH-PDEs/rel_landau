"""
Quadrature convergence check: compute a few known-nonzero collision tensor
entries at different (N_LAGUERRE, N_LEBEDEV) orders and report relative
change vs the baseline (9, 7).

Run from src/:   python quad_convergence.py
"""

import numpy as np
import sympy as sp
from scipy.special import roots_genlaguerre
from pylebedev import PyLebedev

from quadrature import unpack_quad
from integrand import pieces
from landau import operator
from kern import kernel

def build_quad(n_lag, n_leb):
    alpha = 1/2
    x, w_r = roots_genlaguerre(n_lag, alpha, False)
    lag = [[np.sqrt(2*pt), w*np.sqrt(2)] for pt, w in zip(x, w_r)]

    leblib = PyLebedev()
    s, w_spher = leblib.get_points_and_weights(n_leb)
    leb = [[p, 4*np.pi*w] for p, w in zip(s, w_spher)]

    return [[rp, ap, rq, aq] for rp in lag for ap in leb
                              for rq in lag for aq in leb]

def compute(select, kern, quad):
    k, f, g, test = pieces(select, kern)
    return operator(k, f, g, test, quad)

def main():
    r      = sp.symbols('r')
    energy = sp.sqrt(1 + r**2)
    kern   = kernel(energy, verbose=False, rel=True)

    # known nonzero entries from previous energy_compare run
    selects = [
        [[0, 2,-2], [0, 0, 0], [0, 2,-2]],   # ~-77
        [[1, 2, 0], [1, 2, 0], [1, 2, 0]],   # ~460
        [[1, 2, 1], [0, 2, 0], [0, 2, 1]],   # ~104
        [[2, 0, 0], [0, 1, 1], [0, 1, 1]],   # ~19
        [[1, 1,-1], [1, 1,-1], [1, 2, 2]],   # ~-140
    ]

    # (n_lag, n_leb) orders to test; (9,7) is the baseline
    orders = [(7, 7), (9, 7), (11, 7), (9, 11), (11, 11)]
    baseline_order = (9, 7)

    # precompute all quads
    quads = {o: build_quad(*o) for o in orders}
    print(f"quadrature sizes: { {o: len(q) for o, q in quads.items()} }")
    print()

    # compute baseline values
    baseline = {str(s): compute(s, kern, quads[baseline_order]) for s in selects}

    # header
    col = 14
    print(f"{'entry':<35}", end='')
    for o in orders:
        label = f"{o[0]}x{o[1]}"
        print(f"  {label:>{col}}", end='')
    print()
    print("-" * (35 + col*len(orders) + 2*len(orders)))

    for sel in selects:
        key = str(sel)
        ref = baseline[key]
        print(f"{key:<35}", end='')
        for o in orders:
            v = compute(sel, kern, quads[o])
            if o == baseline_order:
                print(f"  {v:>{col}.4f}", end='')
            else:
                rel = abs(v - ref) / abs(ref) if ref != 0 else abs(v)
                print(f"  {rel:>{col}.2e}", end='')
        print()

    print()
    print(f"baseline column ({baseline_order[0]}x{baseline_order[1]}) shows raw value; "
          "others show relative change vs baseline.")

if __name__ == "__main__":
    main()
