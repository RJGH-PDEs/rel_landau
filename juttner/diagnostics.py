"""The relative entropy H = int f ln(f / w), copied from the Coulomb code (coulomb_landau, landau/diagnostics.py)."""
import numpy as np


def entropy(grid, g):
    """H, leaving out where f < 0, and the mass of the negative part of f."""
    h = grid.ratio(g); pos = h > -1
    with np.errstate(all='ignore'):
        log = np.where(pos, np.log1p(np.where(pos, h, 0)), 0)
        small = h * h * (1 / 2 - h * (1 / 6 - h * (1 / 12 - h / 20)))                   # (1+h) ln(1+h) - h loses digits there
        H = grid.mean(np.where(abs(h) < 1e-3, small, np.where(pos, (1 + h) * log - h, 0)))
        negative = grid.mean(np.where(pos, 0, -1 - h))
    return H, negative
