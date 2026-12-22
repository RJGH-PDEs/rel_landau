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
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
from scipy.special import roots_legendre

from juttner.round import Energy, orthonormal, roots_genlaguerre, roots_laguerre, tanh_sinh, values


def legendre(L, mu):
    """Y_l = sqrt(2l+1) P_l(mu) and dY_l/dmu, l < L: [l, ...]."""
    P, D = np.zeros((L,) + np.shape(mu)), np.zeros((L,) + np.shape(mu)); P[0] = 1
    if L > 1:
        P[1] = mu; D[1] = 1
    for l in range(1, L - 1):
        P[l + 1] = ((2 * l + 1) * mu * P[l] - l * P[l - 1]) / (l + 1)
        D[l + 1] = D[l - 1] + (2 * l + 1) * P[l]
    c = np.sqrt(2 * np.arange(L) + 1).reshape((L,) + (1,) * np.ndim(mu))
    return c * P, c * D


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
            self.T = self._assemble(n_x or 2 * n + 40, n_t or 2 * L + 6, n_c, n_b or 2 * L + 10, workers, verbose)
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

    def _assemble(self, n_x, n_t, n_c, n_b, workers, verbose):
        """T = sum over the nodes (a, b) of p of phi(p)[s] M_ab[i, r]. A job is one radial node a and a batch of nodes b of mu_p; it returns
        the slices (phi, M), at most ~64 MB. Only this process holds the N^3 tensor: memory ~ N^3 + workers (process + batch), not
        workers N^3. The default number of workers is capped so that this stays below half the machine's memory."""
        rules, N = (n_x, n_t, n_c, n_b), self.n * self.L
        T = np.zeros((N, N, N))
        batch = int(max(1, min(n_t, 64e6 // (8 * N * N))))
        jobs = [(self, a, rules, range(b, min(b + batch, n_t))) for a in range(n_x) for b in range(0, n_t, batch)]

        def add(part):
            Phi, M = part                                                   # [b, s], [b, i, r]
            for i in range(N):
                T[i] += Phi.T @ M[:, i, :]

        workers = workers or default_workers(N, batch)
        if workers == 1:
            for job in jobs:
                add(_node(job))
            return T
        threads = os.environ.get('VECLIB_MAXIMUM_THREADS'); os.environ['VECLIB_MAXIMUM_THREADS'] = '1'   # one BLAS thread per process
        try:
            with ProcessPoolExecutor(workers, mp_context=get_context('spawn')) as pool:
                for j, part in enumerate(pool.map(_node, jobs)):
                    add(part); del part
                    if verbose:
                        print(f'  job {j + 1}/{len(jobs)} ({workers} workers)', end='\r', flush=True)
        finally:
            if threads is None:
                os.environ.pop('VECLIB_MAXIMUM_THREADS')
            else:
                os.environ['VECLIB_MAXIMUM_THREADS'] = threads
        return T

    def _node(self, a, rules, bs=None):
        """The contribution of the radial node a of p (and the nodes bs of mu_p, default all) to T, as slices: phi(p)[s] (with the
        weights) and M[i, r], one per node b."""
        n_x, n_t, n_c, n_b = rules
        e, N = self.energy, self.n * self.L
        xp, wp = roots_genlaguerre(n_x, .5); wp = wp * e.jacobian(xp) / self.Z; rp = e.r(xp)
        mp, wm = roots_legendre(n_t)
        u, wu = roots_legendre(n_x); u, wu = (u + 1) / 2, wu / 2
        yq, wy = roots_laguerre(n_x)
        s, ws = tanh_sinh(n_c); beta = 2 * np.pi * np.arange(n_b) / n_b
        sn = np.sqrt(s * (2 - s))
        cb, sb = np.cos(beta), np.sin(beta)
        bs = range(n_t) if bs is None else bs
        Phi, M = np.empty((len(bs), N)), np.empty((len(bs), N, N))
        xq = np.r_[xp[a] * u**2, xp[a] + yq]; rq = e.r(xq)
        dxq = np.r_[2 * xp[a] * u * wu * np.exp(-xq[:n_x]), np.exp(-xp[a]) * wy]
        wq = dxq * rq**2 * e.theta / e.slope(rq) / self.Z                       # w(q) r_q^2 dr_q
        radp = self.radial(rp[a:a + 1]); A, B, C, xr = self.radial(rq); Bt = B - A * xr                      # [l, k, rq]
        gp, gq = np.sqrt(1 + rp[a]**2), np.sqrt(1 + rq**2)
        for j, b in enumerate(bs):
            st = np.sqrt(1 - mp[b]**2)
            ep, e1, e2 = np.array([st, 0, mp[b]]), np.array([mp[b], 0, -st]), np.array([0, 1., 0])
            # e_q and e_p - e_q on the angular nodes [c, beta, 3]
            side = sn[:, None, None] * (cb[:, None] * e1 + sb[:, None] * e2)[None]
            eq = (1 - s)[:, None, None] * ep + side
            dpq = s[:, None, None] * ep - side
            eq, dpq = eq.reshape(-1, 3), dpq.reshape(-1, 3)
            wang = (ws[:, None] * np.full(n_b, 2 * np.pi / n_b)).ravel()
            phi_p, Gr_p, Gz_p, _ = (v[0, 0] for v in self.basis(radp, np.array([mp[b]])))
            grad_p = Gr_p[None] * ep[:, None] + Gz_p[None] * np.array([0, 0, 1.])[:, None]          # [3, N]
            # kernel on [rq, ang]
            c = 1 - s; cc = np.repeat(c, n_b); ssn = np.repeat(sn, n_b)
            y = (rp[a] - rq)[:, None, None] * ep + rq[:, None, None] * dpq[None]                     # p - q, [rq, ang, 3]
            y2 = (rp[a] - rq)[:, None]**2 + 2 * rp[a] * rq[:, None] * np.repeat(s, n_b)[None]
            pq = rp[a] * rq[:, None] * cc[None]
            rho = (y2 + (rp[a] * rq[:, None] * ssn[None])**2) / (gp * gq[:, None] + 1 + pq); tau = rho + 2
            lam = (rho + 1)**2 / (gp * gq[:, None]) / (rho * tau)**1.5
            P = rp[a] * ep; Qv = rq[:, None, None] * eq[None]                                          # p and q, [rq, ang, 3]
            wt = lam * wq[:, None] * wang[None]
            # Phi e_q and Phi e_z, [rq, ang, 3]: Phi u = Lambda [rho tau u - y (y.u) + rho (p (q.u) + q (p.u))]
            pe = (P @ eq.T)[None]                                                                      # p.e_q
            Pq = (rho * tau)[..., None] * eq[None] - y * (pe - rq[:, None])[..., None] \
                + rho[..., None] * (P * rq[:, None, None] + Qv * pe[..., None])
            Pz = (rho * tau)[..., None] * np.array([0, 0, 1.]) - y * y[..., 2:3] \
                + rho[..., None] * (P * Qv[..., 2:3] + Qv * P[2])
            Pq *= wt[..., None]; Pz *= wt[..., None]
            kernel = {(0, 0): (eq[None] * Pq).sum(-1), (0, 1): (eq[None] * Pz).sum(-1), (1, 0): Pq[..., 2], (1, 1): Pz[..., 2]}
            # basis functions are radial x angular: test gradient (Gr, Gz) = (B Y + C E, C D), trial (Gt, Gz) = (Bt Y + C E, C D),
            # on e_q and e_z. Sum over the angles first, for each pair of degrees (cost ~ L^2), then over the radii (cost ~ N^2).
            Y, Dd = legendre(self.L, eq[:, 2]); E = np.arange(self.L)[:, None] * Y - eq[:, 2] * Dd
            test, trial = [(B, Y, 0), (C, E, 0), (C, Dd, 1)], [(Bt, Y, 0), (C, E, 0), (C, Dd, 1)]
            W, V = np.zeros((self.L, self.n, self.L, self.n)), np.zeros((3, self.L, self.n))
            for Ri, Ai, di in test:
                for Rr, Ar, dr in trial:
                    K = np.einsum('la,ra,ma->rlm', Ai, kernel[di, dr], Ar, optimize=True)
                    W += np.einsum('lkr,mjr,rlm->lkmj', Ri, Rr, K, optimize=True)
            for Rr, Ar, dr in trial:
                S = np.einsum('rac,ma->rcm', Pz if dr else Pq, Ar, optimize=True)
                V += np.einsum('mjr,rcm->cmj', Rr, S, optimize=True)
            W = W.transpose(1, 0, 3, 2).reshape(N, N); V = V.transpose(0, 2, 1).reshape(3, N)          # flat index k L + l
            Phi[j], M[j] = 2 * np.pi * wm[b] * wp[a] * phi_p, grad_p.T @ V - W
        return Phi, M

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


def _node(job):
    X, a, rules, bs = job
    return X._node(a, rules, bs)


def default_workers(N, batch, process=0.7e9):
    """All cores, but no more than half the physical memory: the N^3 tensor here, and per worker its process (~0.5-0.7 GB measured)
    and a batch of slices in flight (twice: built and pickled)."""
    try:
        memory = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')
    except (ValueError, OSError, AttributeError):
        return os.cpu_count()
    room = memory / 2 - 1.2 * 8 * N**3
    return int(max(1, min(os.cpu_count(), room // (process + 2 * 8 * batch * (N * N + N)))))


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
