"""The relative entropy H = int f ln(f / w), copied from the Coulomb code (coulomb_landau, landau/diagnostics.py), and the grids it needs."""
import numpy as np


class Grid:
    """Means for the probability measure w dp: radial nodes x with weights m, times nodes on the sphere with weights wa (each set of weights
    has sum 1; wa = None: round data, no angles). Each operator adds the values of its basis at the nodes, and ratio(g) = sum_j g_j phi_j there."""

    def __init__(self, x, m, wa=None):
        self.x, self.m = x, m; self.m2 = m if wa is None else m[:, None] * wa[None]

    def mean(self, v):
        """int v w dp, v on the nodes [..., radius] or [..., radius, angle]."""
        return (v * self.m2).sum(tuple(range(-self.m2.ndim, 0)))

    def weighted(self, log_v):
        """m v, from log v: no overflow where v is huge and m is 0."""
        with np.errstate(divide='ignore'):
            return np.exp(np.log(self.m).reshape((-1,) + (1,) * (self.m2.ndim - 1)) + log_v)


def entropy(grid, g):
    """H, leaving out where f < 0, and the mass of the negative part of f."""
    h = grid.ratio(g); pos = h > -1
    with np.errstate(all='ignore'):
        log = np.where(pos, np.log1p(np.where(pos, h, 0)), 0)
        small = h * h * (1 / 2 - h * (1 / 6 - h * (1 / 12 - h / 20)))                   # (1+h) ln(1+h) - h loses digits there
        H = grid.mean(np.where(abs(h) < 1e-3, small, np.where(pos, (1 + h) * log - h, 0)))
        negative = grid.mean(np.where(pos, 0, -1 - h))
    return H, negative
