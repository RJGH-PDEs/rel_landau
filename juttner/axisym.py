"""The relativistic Landau operator for axisymmetric data (m = 0, any l), with the Juttner weight. A proof of concept beyond round data.

Basis (the round one, juttner/round.py, times solid harmonics):
  test  phi_{k,l}(p) = c_l P_k^(l)(x) |p|^l Y_l(mu),  x = (gamma - 1) / theta,  mu = cos(angle to e_z),  Y_l = sqrt(2l + 1) P_l (Legendre),
  trial psi_{k,l} = w phi_{k,l},  w = exp(-x) / Z the Juttner (a probability density).
P_k^(l) are orthonormal for r^(2l) w r^2 dr (Lanczos, one family per l), c_l normalises, so <phi_i, psi_j> = delta_ij: the mass matrix is
the identity, and f = sum_j f_j psi_j has f_j = int f phi_j dp. Test functions include 1 (k = l = 0), gamma (k = 1, l = 0) and
p_z (k = 0, l = 1): mass, energy and momentum are conserved exactly with the true kernel. r^l Y_l is a polynomial in p, so the basis is smooth at 0.

Weak form (main.tex, Eq. 11 with select = [test, f(p), grad g(q)]):
  T[i, s, r] = int int psi_s(p) grad psi_r(q) . Phi(p, q) (grad phi_i(p) - grad phi_i(q)) dq dp,   d/dt f_i = sum T[i, s, r] f_s f_r.
Kernel as in juttner/round.py (Strain-Taskovic): Phi = Lambda [rho tau I - y y^T + rho (p q^T + q p^T)], y = p - q.

Quadrature. p: x_p by Gauss-Laguerre (alpha = 1/2), mu_p by Gauss-Legendre, its azimuth free (axisymmetry). q: in spherical coordinates
about e_p: the radius as in the round code (split at x_p, the kink), s = 1 - e_p.e_q by tanh-sinh (the 1/|p - q| singularity), the azimuth
beta about e_p by the trapezoid rule (periodic and a trigonometric polynomial: exact). y = p - q is formed without cancellation."""
import numpy as np
from scipy.special import roots_legendre

from juttner import check
from juttner.harmonics import legendre
from juttner.round import Energy, orthonormal, roots_genlaguerre, values


class AxisymOperator:
    """Q for axisymmetric data, the interface of juttner/round.py's RoundOperator: coefficients f[..., k, l], k < n, l < L
    (n and L count functions: K + 1 and L + 1 of the note, whose degrees are k <= K, l <= L).
    n_x: radial nodes (p, and each side of q), default 2 n + 40 (paper/audit.md, F1); n_t: nodes in mu_p; n_c: in s, enough for L <= 32 (81 was not: paper/audit.md, F9); n_b: in beta. assemble = False builds the basis only.
    builder: 'layers' (default) computes the angular integrals with vector spherical harmonics (juttner/layers.py: 1D integrals in s,
    fast, one process; dense = False keeps only the blocks that juttner/full.py stores, X.blocks, and no dense X.T); 'quadrature' integrates over all the angles (_assemble below: the independent check, parallel over
    `workers` processes, default all cores within half the memory). n_t, n_b and workers are for 'quadrature' only."""

    def __init__(self, n, L, theta=1., n_x=None, n_t=None, n_c=121, n_b=None, n_mu=600, workers=None, verbose=False, assemble=True,
                 builder='layers', dense=True):
        self.n, self.L, self.theta, self.degrees = n, L, theta, np.arange(L)
        self.energy = e = Energy('relativistic', theta)
        x, wx = roots_genlaguerre(n_mu, .5); m = wx * e.jacobian(x); r = e.r(x)
        self.Z = 4 * np.pi * m.sum(); m0 = m / m.sum()
        self.rec, self.scale = [], np.zeros(L)
        for l in range(L):
            ml = m0 * r**(2 * l); self.rec.append(orthonormal(x, ml / ml.sum(), n - 1)); self.scale[l] = 1 / np.sqrt(ml.sum())
        self.invariants = [self.flat(0, 0), self.flat(1, 0), self.flat(0, 1)] if L > 1 else [0, 1]
        if assemble and builder == 'layers' and not dense:                 # for juttner/full.py: the blocks only
            from juttner.layers import assemble as by_layers
            self.blocks, self.residual = by_layers(self, n_x or 2 * n + 40, n_c, blocks=True)
            return
        if assemble and builder == 'layers':
            from juttner.layers import assemble as by_layers
            self.T = by_layers(self, n_x or 2 * n + 40, n_c)
        elif assemble:                                                      # before the grid: the workers get a copy of self
            self.T = check.assemble(self, n_x or 2 * n + 40, n_t or 2 * L + 6, n_c, n_b or 2 * L + 10, workers, verbose)
        self.grid = Grid(self, x, m0)
        if not assemble:                                                    # the basis only (to evaluate saved coefficients)
            return
        zero, T = self.invariants, self.T                                   # in place: T can be most of the memory
        self.residual = abs(T[zero]).max() / max(T.max(), -T.min())        # rows of 1, gamma, p_z before they are set to 0
        T[zero] = 0
        for i in range(len(T)):                                             # T = (T + T^(s <-> r)) / 2
            T[i] += T[i].T.copy(); T[i] /= 2
        self.Q = self.T.reshape(n, L, n, L, n, L)

    def flat(self, k, l):
        return k * self.L + l

    # the basis: values and gradients, gradient = Gr e_r + Gz e_z
    def radial(self, r):
        """[l, k, ...]: c_l P r^l, c_l P' x_r r^l, c_l P r^(l-1) (0 for l = 0); and x_r = dx/dr."""
        x = self.energy.E(r) - 1; x = x / self.theta; xr = self.energy.slope(r) / self.theta
        A, B, C = (np.zeros((self.L, self.n) + np.shape(r)) for _ in range(3))
        for l, (a, b) in enumerate(self.rec):
            P, D = values(a, b, x); s = self.scale[l]
            A[l], B[l] = s * P * r**l, s * D * xr * r**l
            if l:
                C[l] = s * P * r**(l - 1)
        return A, B, C, xr

    def basis(self, rad, mu):
        """phi, Gr, Gz and Gr of the trial function (divided by w) on the product of radial points (from radial) and angles mu:
        [radial, angle, k * L + l]."""
        A, B, C, xr = rad; Y, D = legendre(self.L, mu); l = np.arange(self.L)[:, None]; N = self.n * self.L
        R = lambda X: np.moveaxis(X, -1, 0).transpose(0, 2, 1).reshape(-1, 1, N)                         # [radial, 1, (k, l)]
        U = lambda Z: np.broadcast_to(Z.T[:, None, :], (Z.shape[1], self.n, self.L)).reshape(1, -1, N)   # [1, angle, (k, l)]
        Ar, Br, Cr = R(A), R(B), R(C); Yb, Db, Eb = U(Y), U(D), U(l * Y - mu * D)
        phi = Ar * Yb; Gr = Br * Yb + Cr * Eb; Gz = Cr * Db
        return phi, Gr, Gz, Gr - phi * xr[:, None, None]

    def __call__(self, f, g=None):
        g = f if g is None else g
        N = self.n * self.L; F, G = f.reshape(f.shape[:-2] + (N,)), g.reshape(g.shape[:-2] + (N,))
        return np.einsum('isr,...s,...r->...i', self.T, F, G, optimize=True).reshape(f.shape)

    def linearized(self, l=0):
        """Matrix of g -> -(Q(w, g) + Q(g, w)) on the functions of degree l; w = psi_00."""
        return -2 * self.Q[:, l, 0, 0, :, l]

    def coupling(self):
        """Largest entry of the linearised operator between different l (zero by rotation invariance), relative."""
        D = -2 * self.T[:, 0, :].reshape(self.n, self.L, self.n, self.L)
        off = D * (np.arange(self.L)[:, None] != np.arange(self.L)[None, :])[None, :, None, :]
        return abs(off).max() / abs(D).max()

    def ratio_at(self, f, r, mu):
        """sum_j f_j phi_j at the points (r, mu), i.e. (f / w) there; f[..., k, l]."""
        A = self.radial(np.ravel(r))[0]; Y = legendre(self.L, np.ravel(mu))[0]                   # [l, k, pt], [l, pt]
        return np.einsum('...kl,lkp,lp->...p', f, A, Y).reshape(f.shape[:-2] + np.shape(r))

    def moments(self, f):
        """Mass int f, momentum int p_z f and energy int gamma f, exact from the coefficients of 1, p_z and gamma."""
        a, b = self.rec[0]; s1 = self.scale[1] * np.sqrt(3)                                      # phi_01 = s1 p_z
        return f[..., 0, 0], f[..., 0, 1] / s1, f[..., 0, 0] * (1 + self.theta * a[0]) + self.theta * b[1] * f[..., 1, 0]

    def project(self, log_ratio, n_a=64):
        """f_j = int f phi_j dp from log(f / w) as a function of (r, mu)."""
        mu, wmu = roots_legendre(n_a); G = self.grid; r = self.energy.r(G.x)
        phi = self.basis(self.radial(r), mu)[0]                                     # [r, mu, N]
        F = G.weighted(log_ratio(r[:, None], mu[None])) * wmu[None] / 2
        return np.einsum('ra,raj->j', F, phi).reshape(self.n, self.L)


class Grid:
    """Diagnostics on (x nodes) x (Gauss-Legendre in mu): h = f / w - 1, and means for w dp."""

    def __init__(self, X, x, m, n_a=48):
        self.X, self.x, self.m = X, x, m; self.mu, self.wmu = roots_legendre(n_a)
        self.m2 = m[:, None] * self.wmu[None] / 2
        self.phi = X.basis(X.radial(X.energy.r(x)), self.mu)[0]                    # [r, mu, N]

    def ratio(self, g):
        return np.einsum('...j,raj->...ra', g.reshape(g.shape[:-2] + (-1,)), self.phi)

    def mean(self, v):
        return (v * self.m2).sum((-2, -1))

    def weighted(self, log_v):
        with np.errstate(divide='ignore'):
            return np.exp(np.log(self.m)[:, None] + log_v)
