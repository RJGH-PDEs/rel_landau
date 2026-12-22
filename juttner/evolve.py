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


def etd_coefficients(c, M=32):
    """Cox-Matthews ETDRK4 coefficients for c = -lambda h (any shape), by the contour average of Kassam and Trefethen (2005):
    no cancellation for small |c|, and c = 0 (the invariants) is fine."""
    r = c[..., None] + np.exp(1j * np.pi * (np.arange(1, M + 1) - .5) / M)
    mean = lambda v: v.mean(-1).real
    return (mean((np.exp(r / 2) - 1) / r), mean((-4 - r + np.exp(r) * (4 - 3 * r + r * r)) / r**3),
            mean((2 + r + np.exp(r) * (r - 2)) / r**3), mean((-4 - 3 * r - r * r + np.exp(r) * (4 - r)) / r**3))


def steps(quad, lam, y, times, refine=1, scheme='etd', h_min=.01, h_max=.5):
    """y at times[1:] (a generator), for y' = -lam y + quad(y), y(0) = y; lam has the shape of y. The step is chosen once for each interval
    between output times, from the time t at its start: 1% of t, at least h_min and at most h_max, divided by `refine`.
    scheme 'etd': ETDRK4 (Cox and Matthews 2002); every steady state of the ODE is a fixed point, for any step.
    scheme 'lawson': RK4 on the integrating factor (the Coulomb code's); its fixed points are not those of the ODE, unless quad = 0 there."""
    if scheme not in ('etd', 'lawson'):
        raise ValueError(f"scheme is 'etd' or 'lawson', not {scheme!r}")
    t = 0.
    for end in times[1:]:
        m = int(np.ceil((end - t) / min(h_max, max(h_min, .01 * t)) * refine)); h = (end - t) / m; e = np.exp(-lam * h / 2)
        if scheme == 'etd':
            q, f1, f2, f3 = (h * c for c in etd_coefficients(-lam * h))
        for _ in range(m):
            if scheme == 'etd':
                Nu = quad(y); a = e * y + q * Nu; Na = quad(a); b = e * y + q * Na; Nb = quad(b)
                c = e * a + q * (2 * Nb - Nu); y = e * e * y + f1 * Nu + 2 * f2 * (Na + Nb) + f3 * quad(c)
            else:
                k1 = quad(y); k2 = quad(e * (y + h / 2 * k1)); k3 = quad(e * y + h / 2 * k2); k4 = quad(e * (e * y + h * k3))
                y = e * e * (y + h / 6 * k1) + h / 3 * e * (k2 + k3) + h / 6 * k4
        yield y
        t = end


def evolve(X, b0, times, refine=1, linear=False, scheme='lawson'):
    """g = f - w at each of `times` (times[0] = 0), from the coefficients b0 of f0; the steps are those of steps() above.
    linear = True leaves out Q(g, g). The default scheme 'lawson' is harmless when the end state is g = 0 (round data, w the end state), but
    makes an error of order (lambda h)^k otherwise: use scheme = 'etd' when the end state is not w, e.g. a drifting Juttner."""
    lam, V = np.linalg.eigh(linear_matrices(X)); lam = lam.T
    to, back = lambda g: np.einsum('ckj,...kc->...jc', V, g), lambda y: np.einsum('ckj,...jc->...kc', V, y)
    quad = (lambda y: 0 * y) if linear else (lambda y: to(X(back(y))))
    g = perturbation(b0)
    return np.array([g] + [back(y) for y in steps(quad, lam, to(g), times, refine, scheme)])
