"""The relativistic Landau operator for round data (l = 0), and its nonrelativistic twin, with the same code.

Basis: Rodrigo's Petrov-Galerkin scheme (main.tex), with the weight its conclusion asks for, and the energy E as the radial variable. Test functions are polynomials P_k(x) in
x = (E - E(0)) / theta, orthonormal for the probability measure mu = w dp, w = exp(-x) / Z; trial functions are psi_k = w P_k.
  relativistic: E = gamma = sqrt(1 + |p|^2), w is the Juttner equilibrium at temperature theta (units m = c = 1);
  'coulomb':    E = |p|^2 / 2, w is the Gaussian; for theta = 1 this is the round space of the Coulomb paper
               (coulomb_landau, landau/radial.py): experiments/juttner_relaxation/coulomb_rates_n12.csv holds its rates, for the check.
Then 1 and E are test functions (P_0 = 1, P_1 is linear in E): mass and energy are conserved exactly, and Q(w, w) = 0.

Kernel (Strain and Taskovic's notation; main.tex, Section 2):
  Phi = Lambda S, Lambda = (rho + 1)^2 / (g_p g_q) (rho tau)^(-3/2), S = rho tau I - (p - q)(p - q)^T + rho (p q^T + q p^T),
  rho = g_p g_q - p.q - 1 = (|p - q|^2 + |p x q|^2) / (g_p g_q + 1 + p.q), tau = rho + 2.
For small momenta Phi -> (I - y y^T / |y|^2) / |y|, y = p - q: the nonrelativistic Landau kernel.

Round weak form: with c = e_p . e_q,
  <Q(psi_s, psi_r), phi_i> = 8 pi^2 int int r_p^2 r_q^2 psi_s(r_p) psi_r'(r_q) int_{-1}^{1} [phi_i'(r_p) a - phi_i'(r_q) b] dc dr_q dr_p,
  a = e_q . Phi e_p, b = e_q . Phi e_q.
Quadrature: x_p by generalized Gauss-Laguerre (alpha = 1/2); x_q split at x_p (the kink, as in the Coulomb paper): Gauss-Legendre
in u on [0, x_p] with x_q = x_p u^2, Gauss-Laguerre in y = x_q - x_p beyond; c by tanh-sinh in s = 1 - c, for the 1/|p - q| singularity."""
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import eigh_tridiagonal
from scipy.special import gamma

from juttner.diagnostics import Grid


def roots_genlaguerre(n, alpha):
    """Gauss rule for x^alpha exp(-x) on (0, inf). Nodes by Golub-Welsch; each weight 1 / sum_k p_k(x)^2 (orthonormal Laguerre),
    summed with a running scale, so that tiny weights keep their relative accuracy (scipy overflows, and eigenvector weights
    have only absolute accuracy: noise of 1e-16 at large x, where the polynomials are huge)."""
    k = np.arange(n); x = eigh_tridiagonal(2 * k + alpha + 1, -np.sqrt(k[1:] * (k[1:] + alpha)), eigvals_only=True)
    p0, p1 = np.zeros_like(x), np.full_like(x, 1 / np.sqrt(gamma(alpha + 1))); S, log = p1 * p1, np.zeros_like(x)
    for j in range(n - 1):
        p0, p1 = p1, ((x - (2 * j + alpha + 1)) * p1 - np.sqrt(j * (j + alpha)) * p0) / np.sqrt((j + 1) * (j + 1 + alpha))
        S += p1 * p1; big = S > 1e100
        p0[big] *= 1e-50; p1[big] *= 1e-50; S[big] *= 1e-100; log[big] += np.log(1e100)
    return x, np.exp(-np.log(S) - log)


def roots_laguerre(n):
    return roots_genlaguerre(n, 0.)


class Energy:
    """E(r), E'(r) = dE/dr and r(x), for x = (E - E(0)) / theta."""

    def __init__(self, kind, theta):
        self.kind, self.theta = kind, theta

    def r(self, x):
        t = self.theta * x
        return np.sqrt(t * (2 + t)) if self.kind == 'relativistic' else np.sqrt(2 * t)

    def E(self, r):
        return np.sqrt(1 + r * r) if self.kind == 'relativistic' else r * r / 2

    def slope(self, r):                                  # dE/dr
        return r / np.sqrt(1 + r * r) if self.kind == 'relativistic' else r

    def jacobian(self, x):
        """r^2 dr/dx / sqrt(x): smooth, so that a Gauss-Laguerre rule with alpha = 1/2 does int ... r^2 dr."""
        r = self.r(x)
        with np.errstate(invalid='ignore', divide='ignore'):
            out = r * r * self.theta / self.slope(r) / np.sqrt(x)
        limit = self.theta * np.sqrt(2 * self.theta)        # x -> 0, both kinds
        return np.where(x > 0, out, limit)


def orthonormal(x, m, K):
    """Recurrence of the polynomials orthonormal for the discrete measure sum m_n delta(x_n), degrees 0..K: Lanczos with full
    reorthogonalisation (stable). Returns a[0..K], b[1..K]: x P_k = b_{k+1} P_{k+1} + a_k P_k + b_k P_{k-1}."""
    s = np.sqrt(m); Q = np.zeros((K + 1, len(x))); Q[0] = s / np.linalg.norm(s); a, b = np.zeros(K + 1), np.zeros(K + 2)
    for k in range(K + 1):
        v = x * Q[k]
        for _ in range(2):
            v -= Q[:k + 1].T @ (Q[:k + 1] @ v)
        a[k] = Q[k] @ (x * Q[k])
        if k < K:
            b[k + 1] = np.linalg.norm(v); Q[k + 1] = v / b[k + 1]
    return a, b


def values(a, b, x):
    """P_k(x) and P_k'(x), [k, ...]."""
    K = len(a) - 1; P, D = np.zeros((K + 1,) + np.shape(x)), np.zeros((K + 1,) + np.shape(x)); P[0] = 1
    if K:
        P[1] = (x - a[0]) / b[1]; D[1] = 1 / b[1]
    for k in range(1, K):
        P[k + 1] = ((x - a[k]) * P[k] - b[k] * P[k - 1]) / b[k + 1]
        D[k + 1] = ((x - a[k]) * D[k] + P[k] - b[k] * D[k - 1]) / b[k + 1]
    return P, D


def kernel_scalars(rp, rq, s):
    """rho, rho tau and Lambda of the relativistic kernel (note, below eq:landau) for |p| = rp, |q| = rq, e_p . e_q = 1 - s. rho is written so
    that nothing cancels when p is close to q: rho = (|p - q|^2 + |p x q|^2) / (g_p g_q + 1 + p.q)."""
    gp, gq = np.sqrt(1 + rp * rp), np.sqrt(1 + rq * rq)
    rho = ((rp - rq)**2 + 2 * rp * rq * s + (rp * rq)**2 * s * (2 - s)) / (gp * gq + 1 + rp * rq * (1 - s)); rho_tau = rho * (rho + 2)
    return rho, rho_tau, (rho + 1)**2 / (gp * gq) / rho_tau**1.5


def kernel(kind, rp, rq, s):
    """a = e_q . Phi e_p and b = e_q . Phi e_q, with e_p . e_q = c = 1 - s; written so that nothing cancels when p is close to q."""
    d, c = rp - rq, 1 - s
    ep_y, eq_y = d + rq * s, d - rp * s                  # e_p . (p - q), e_q . (p - q)
    if kind == 'coulomb':
        y2 = d * d + 2 * rp * rq * s; y = np.sqrt(y2)    # |p - q|^2
        return (c - eq_y * ep_y / y2) / y, (1 - eq_y**2 / y2) / y
    rho, rho_tau, lam = kernel_scalars(rp, rq, s)
    return lam * (rho_tau * c - eq_y * ep_y + rho * rp * rq * (c * c + 1)), lam * (rho_tau - eq_y**2 + 2 * rho * rp * rq * c)


def outer_rule(energy, Z, n_x):
    """x, r and the weights of w r^2 dr for the outer radius: Gauss-Laguerre in x (alpha = 1/2, the Jacobian in the weights)."""
    x, wx = roots_genlaguerre(n_x, .5)
    return x, energy.r(x), wx * energy.jacobian(x) / Z


def inner_rule(energy, Z, cut, n_x):
    """x, r and the weights of w r^2 dr for the inner radius, split at the kink x = cut (|p| = |q|), one row per entry of cut: Gauss-Legendre in u
    on [0, cut] with x = cut u^2 (r is smooth in u), then Gauss-Laguerre in x - cut; n_x nodes on each side."""
    u, wu = leggauss(n_x); u, wu = (u + 1) / 2, wu / 2
    y, wy = roots_laguerre(n_x); c = np.asarray(cut)[:, None]
    x = np.concatenate([c * u**2, c + y], 1); r = energy.r(x)
    dx = np.concatenate([2 * c * u * wu * np.exp(-c * u**2), np.exp(-c) * wy], 1)      # exp(-x) dx
    return x, r, dx * r**2 * energy.theta / energy.slope(r) / Z


def tanh_sinh(n, T=3.2):
    """Nodes s in (0, 2) and weights for int_0^2 ds, clustered at both ends; s and 2 - s without cancellation."""
    t = np.linspace(-T, T, n); h = t[1] - t[0]; z = np.pi / 2 * np.sinh(t)
    s = 2 / (1 + np.exp(-2 * z)); w = h * np.pi / 2 * np.cosh(t) * 4 * np.exp(-2 * abs(z)) / (1 + np.exp(-2 * abs(z)))**2
    return s, w


class RoundOperator:
    """Q for l = 0, with the interface the stepper (juttner/evolve.py) needs: coefficients f[..., k, 0], the identity mass matrix, and w = psi_0.
    n functions (k < n). n_x: nodes in x_p and on each side of x_q; n_c: nodes in the angle."""

    def __init__(self, n, kind='relativistic', theta=1., n_x=None, n_c=161, n_mu=600):
        self.n, self.L, self.degrees, self.kind, self.theta = n, 1, np.zeros(1, int), kind, theta
        self.energy = e = Energy(kind, theta); n_x = n_x or 2 * n + 40
        x, wx = roots_genlaguerre(n_mu, .5); m = wx * e.jacobian(x)                    # the measure r^2 dr exp(-x), x in place of r
        self.Z = 4 * np.pi * m.sum(); self.a, self.b = orthonormal(x, m / m.sum(), n - 1)
        self.grid = RoundGrid(self, x, m / m.sum())
        self.Q = self._assemble(n_x, n_c)
        self.Q[:2] = 0                                      # the invariants 1 and E, zero up to rounding before this
        self.Q = (self.Q + self.Q.transpose(0, 2, 1)) / 2

    def _assemble(self, n_x, n_c):
        e = self.energy
        xp, rp, wp = outer_rule(e, self.Z, n_x); xq, rq, wq = inner_rule(e, self.Z, xp, n_x)     # [p], [p, q]
        s, ws = tanh_sinh(n_c)
        A = np.zeros((n_x, 2 * n_x)); B = np.zeros_like(A)
        for j in range(len(s)):                                                          # the angle, one node at a time (memory)
            a, b = kernel(self.kind, rp[:, None], rq, s[j]); A += ws[j] * a; B += ws[j] * b
        P, D = values(self.a, self.b, xp); Pq, Dq = values(self.a, self.b, xq)
        grad = lambda D_, r: D_ * e.slope(r) / e.theta                                  # d/dr of P_k(x)
        test_p, test_q = grad(D, rp), grad(Dq, rq)                                       # phi_i'
        trial_q = (Dq - Pq) * e.slope(rq) / e.theta                                      # psi_r' / w
        c = 8 * np.pi**2                                                                 # the two angles; wp and wq already hold w = exp(-x) / Z
        T1 = np.einsum('pq,pq,rpq->pr', wq, A, trial_q)
        T2 = np.einsum('pq,pq,ipq,rpq->pir', wq, B, test_q, trial_q)
        Q = np.einsum('p,ip,sp,pr->isr', wp, test_p, P, T1) - np.einsum('p,sp,pir->isr', wp, P, T2)
        return c * Q

    def __call__(self, f, g=None):
        g = f if g is None else g
        return np.einsum('isr,...s,...r->...i', self.Q, f[..., 0], g[..., 0], optimize=True)[..., None]

    def linearized(self, l=0):
        """Matrix of g -> -(Q(w, g) + Q(g, w)); w = psi_0 has mass 1."""
        return -2 * self.Q[:, 0, :]

    def project(self, log_ratio):
        """Coefficients f_k = int f P_k dp, from log(f / w) as a function of r (in logs: f / w may grow where w is tiny)."""
        r = self.energy.r(self.grid.x)
        return (self.grid.weighted(log_ratio(r)) * self.grid.P).sum(-1)[:, None]


class RoundGrid(Grid):
    """Radial nodes only; P_k(x) there."""

    def __init__(self, X, x, m):
        super().__init__(x, m); self.P = values(X.a, X.b, x)[0]

    def ratio(self, g):
        return np.einsum('...k,kn->...n', g[..., 0], self.P)
