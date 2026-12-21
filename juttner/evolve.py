"""The time stepper, copied from the Coulomb code (coulomb_landau, landau/evolve.py) and cut to round data.

With f = w + g, g' = -D g + Q(g, g). Classical RK4 with the linear part exact (integrating factor), in the eigenvectors of D.
Evolving g, and not f, keeps its relative accuracy when it is far below 1e-16."""
import numpy as np


def perturbation(b):
    """g = f - w from the coefficients b of f; w has the single coefficient b_00 = 1."""
    g = np.array(b); g[..., 0, 0] -= 1
    return g


def linear_matrices(X):
    """[column, k, k]: D for the degree l of each column."""
    D = [(M + M.T) / 2 for M in map(X.linearized, range(X.L))]
    D[0][:2], D[0][:, :2] = 0, 0                                # the invariants: mass, energy
    if X.L > 1:
        D[1][0], D[1][:, 0] = 0, 0                              # momentum
    return np.array(D)[X.degrees]


def evolve(X, b0, times, refine=1, linear=False):
    """g at each of `times` (times[0] = 0), from the coefficients b0 of f0. Steps: 0.01 at first, then 1% of t, at most 0.5; divided by `refine`.
    linear = True leaves out Q(g, g)."""
    lam, V = np.linalg.eigh(linear_matrices(X)); lam = lam.T
    to, back = lambda g: np.einsum('ckj,...kc->...jc', V, g), lambda y: np.einsum('ckj,...jc->...kc', V, y)
    quad = (lambda y: 0 * y) if linear else (lambda y: to(X(back(y))))
    g = perturbation(b0); y, t, out = to(g), 0., [g]
    for end in times[1:]:
        m = int(np.ceil((end - t) / min(.5, max(.01, .01 * t)) * refine)); h = (end - t) / m; e = np.exp(-lam * h / 2)
        for _ in range(m):
            k1 = quad(y); k2 = quad(e * (y + h / 2 * k1)); k3 = quad(e * y + h / 2 * k2); k4 = quad(e * (e * y + h * k3))
            y = e * e * (y + h / 6 * k1) + h / 3 * e * (k2 + k3) + h / 6 * k4
        out.append(back(y)); t = end
    return np.array(out)
