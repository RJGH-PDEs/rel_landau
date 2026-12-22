"""Several species, axisymmetric data (m = 0): the scheme of docs/notes/juttner_species (species.tex), on the bases of juttner/axisym.py.

Species a has mass ratio mu_a = m_a / m_1, charge number Z_a, density n_a, and its own four-velocity u = p / (m_a c). Its basis is
that of juttner/axisym.py at theta_a = T / mu_a, T the common end temperature (units m_1 c^2), so the end state is exact. Coefficients
F[a][k * L + l] (flat, as axisym). The equation (eq. (4) of the note):
    dF^a_i/dt = sum_b K_ab sum_{s,r} ( P^{ab}_{isr} F^a_s F^b_r / mu_b - R^{ab}_{isr} F^b_s F^a_r / mu_a ),   K_ab = Z_a^2 Z_b^2 / mu_a,
    P^{ab} = int int psi^a_s(u) grad psi^b_r(v) . Phi grad phi^a_i(u),   R^{ab} = int int psi^b_s(u) grad psi^a_r(v) . Phi grad phi^a_i(v).
For one species (mu = Z = 1) this is AxisymOperator: P^{aa} - R^{aa} = T.
Assembly: juttner/layers.parts(X_a, X_b) gives (Jp, Jq) = (P^{ab}, R^{ba}), both on the radial pairs (a at u, b at v).
brute() is the independent check: the same halves with a quadrature in all the angles (juttner/axisym.py's, for two bases)."""
import math

import numpy as np
from scipy.optimize import brentq
from scipy.special import kve, roots_legendre

from juttner.axisym import AxisymOperator, legendre
from juttner.diagnostics import entropy
from juttner.evolve import etd_coefficients, perturbation
from juttner.layers import allowed, parts
from juttner.round import roots_genlaguerre, roots_laguerre, tanh_sinh


def bessel_ratio(nu, theta):
    """K_nu(1/theta) / K_2(1/theta); for theta < 1e-3 by the asymptotic series of K (kve underflows to 0 / 0 for tiny theta)."""
    if theta >= 1e-3:
        return kve(nu, 1 / theta) / kve(2, 1 / theta)
    series = lambda v: sum(np.prod([4 * v * v - (2 * j - 1)**2 for j in range(1, k + 1)]) / (math.factorial(k) * 8**k) * theta**k
                           for k in range(12))
    return series(nu) / series(2)


def mean_gamma(theta):
    """<gamma> of the Juttner distribution at rest: K_1(1/theta) / K_2(1/theta) + 3 theta."""
    return bessel_ratio(1, theta) + 3 * theta


def mean_kinetic(theta):
    """<gamma - 1> of the Juttner distribution at rest, without the cancellation in mean_gamma - 1 (cold data: ~ 3 theta / 2)."""
    if theta >= 1e-3:
        return bessel_ratio(1, theta) - 1 + 3 * theta
    c = lambda v, k: np.prod([4 * v * v - (2 * j - 1)**2 for j in range(1, k + 1)]) / (math.factorial(k) * 8**k)
    return sum((c(1, k) - c(2, k)) * theta**k for k in range(1, 12)) / sum(c(2, k) * theta**k for k in range(12)) + 3 * theta


def temperature(g):
    """theta with mean_gamma(theta) = g (g > 1). Cold data: temperature_kinetic, from <gamma - 1>."""
    return temperature_kinetic(g - 1)


def temperature_kinetic(k):
    """theta with mean_kinetic(theta) = k > 0, to relative accuracy ~1e-15 for any k."""
    return brentq(lambda t: mean_kinetic(t) / k - 1, 1e-3 * k, 1e3 * max(k, 1), xtol=1e-300, rtol=1e-15)


def enthalpy(theta):
    """Enthalpy per particle over m c^2 of the Juttner distribution, K_3(1/theta) / K_2(1/theta) = mean_gamma + theta."""
    return bessel_ratio(3, theta)


def drifting(theta, U):
    """<gamma> and <u_z> per particle (lab frame) of the Juttner at rest-frame temperature theta drifting with four-velocity U e_z:
    T^00 / N^0 = (h U0^2 - theta) / U0 and T^0z / N^0 = h U, h the enthalpy."""
    U0 = np.sqrt(1 + U * U); h = enthalpy(theta)
    return (h * U0 * U0 - theta) / U0, h * U


def end_temperature(mu, n, T0, U=None):
    """The common temperature T (units m_1 c^2) of the end state, for Juttner data at temperatures T0 drifting with four-velocities U
    (default at rest; the total momentum must be 0, so that the end state is at rest)."""
    mu, n, T0 = map(np.asarray, (mu, n, T0)); U = np.zeros(len(mu)) if U is None else np.asarray(U, float)
    if not U.any():                                                             # at rest: kinetic energies, exact for cold data too
        E = np.sum(mu * n * np.array([mean_kinetic(t / m) for t, m in zip(T0, mu)]))
        return brentq(lambda T: np.sum(mu * n * np.array([mean_kinetic(T / m) for m in mu])) / E - 1, 1e-3 * T0.min(), 1e3 * T0.max(),
                      xtol=1e-300, rtol=1e-15)
    E = np.sum(mu * n * np.array([drifting(t / m, u)[0] for t, m, u in zip(T0, mu, U)]))
    return brentq(lambda T: np.sum(mu * n * np.array([mean_gamma(T / m) for m in mu])) - E, 1e-14 * mu.max(), 1e3, xtol=1e-15, rtol=1e-15)


def halves(Xp, Xq, n_x=None, n_c=121):
    """Dense (Jp, Jq) [i, s, r] (flat k L + l) of layers.parts: Jp = P^{ab}, Jq = R^{ba} for a = Xp, b = Xq."""
    n, L = Xp.n, Xp.L; raw = parts(Xp, Xq, n_x, n_c)
    Jp, Jq = np.zeros((2, n, L, n, L, n, L))
    for li, ls, lr in ((i, s, r) for i in range(L) for s in range(L) for r in range(L) if allowed(i, s, r)):
        Jp[:, li, :, ls, :, lr], Jq[:, li, :, ls, :, lr] = raw(li, ls, lr)
    N = n * L
    return Jp.reshape(N, N, N), Jq.reshape(N, N, N)


class Mixture:
    """mu, Z, n: per species; T: the end temperature (default: from Juttner data at temperatures T0). n, L: basis sizes (the same for
    every species); U: their four-velocities along z, if drifting (total momentum 0). exact = True sets the invariant rows so that the conservation of Proposition 1 holds to rounding (the residual
    before, relative, is self.residual)."""

    def __init__(self, mu, Z, n_dens, nk, L, T=None, T0=None, U=None, n_x=None, n_c=121, assemble=True, exact=True):
        self.mu, self.Z, self.n_dens = (np.asarray(v, float) for v in (mu, Z, n_dens))
        self.S, self.n, self.L = len(self.mu), nk, L
        self.T = T if T is not None else end_temperature(self.mu, self.n_dens, T0, U)
        self.theta = self.T / self.mu
        self.X = [AxisymOperator(nk, L, th, assemble=False) for th in self.theta]
        self.K = np.outer(self.Z**2, self.Z**2) / self.mu[:, None]
        if not assemble:
            return
        S = self.S; self.P = [[None] * S for _ in range(S)]; self.R = [[None] * S for _ in range(S)]
        res, top = 0., 0.
        for a in range(S):
            for b in range(S):
                Jp, Jq = halves(self.X[a], self.X[b], n_x, n_c)                         # P^{ab}, R^{ba}
                top = max(top, abs(Jp).max(), abs(Jq).max())
                for (k, l), cp, cq in self.invariant_rows(a, b):
                    i = k * L + l; rp, rq = cp * Jp[i], cq * Jq[i]                      # the invariant, from each half
                    res = max(res, abs(rp - rq).max())
                    if exact:
                        m = (rp + rq) / 2; Jp[i], Jq[i] = m / cp, m / cq
                self.P[a][b], self.R[b][a] = Jp, Jq
        self.residual = res / top

    def invariant_rows(self, a, b):
        """((k, l), c_a, c_b): the test function of momentum (u_z = phi_01 / s_1) and of energy (gamma - (1 + theta a_0) = theta b_1 phi_10)
        is c times row (k, l), in the basis of a (Jp) and of b (Jq); the two rows must agree (Proposition 1). Mass: both rows are 0."""
        out = [((1, 0), *[X.theta * X.rec[0][1][1] for X in (self.X[a], self.X[b])])]
        if self.L > 1:
            out.append(((0, 1), *[1 / (X.scale[1] * np.sqrt(3)) for X in (self.X[a], self.X[b])]))
        return out

    def __call__(self, F, G=None):
        """dF/dt: F [species, ..., N] (flat); G: a second argument (the bilinear form B(F, G), B(F, F) = dF/dt)."""
        G = F if G is None else G
        out = np.zeros(np.broadcast_shapes(np.shape(F), np.shape(G)))
        for a in range(self.S):
            for b in range(self.S):
                out[a] += self.K[a, b] * (np.einsum('isr,...s,...r->...i', self.P[a][b], F[a], G[b], optimize=True) / self.mu[b]
                                          - np.einsum('isr,...s,...r->...i', self.R[a][b], G[b], F[a], optimize=True) / self.mu[a])
        return out

    def equilibrium(self):
        """F of the end state: n_a w_a (one coefficient per species)."""
        E = np.zeros((self.S, self.n * self.L)); E[:, 0] = self.n_dens
        return E

    def linear(self):
        """D = -(B(E, .) + B(., E)) on the flat vector [species * N], E = equilibrium()."""
        E, N = self.equilibrium(), self.n * self.L
        cols = np.eye(self.S * N).reshape(-1, self.S, N).transpose(1, 0, 2)        # [species, column, N]
        Ec = np.broadcast_to(E[:, None, :], cols.shape)
        return -(self(Ec, cols) + self(cols, Ec)).transpose(1, 0, 2).reshape(self.S * N, self.S * N).T

    def moments(self, F):
        """Per species: mass, <u_z> and <gamma> integrated (int g, int u_z g, int gamma g); F [species, ..., N]."""
        return np.array([X.moments(F[a].reshape(F[a].shape[:-1] + (self.n, self.L))) for a, X in enumerate(self.X)])

    def totals(self, F):
        """Total momentum sum mu_a int u_z g_a and energy sum mu_a int gamma g_a (units m_1 c, m_1 c^2)."""
        m = self.moments(F)
        return np.einsum('a,a...->...', self.mu, m[:, 1]), np.einsum('a,a...->...', self.mu, m[:, 2])

    def kinetic(self, F):
        """Per species int (gamma - 1) g_a = theta (a_0 F_00 + b_1 F_10), from the coefficients (no cancellation for cold data)."""
        out = []
        for a, X in enumerate(self.X):
            f = F[a].reshape(F[a].shape[:-1] + (self.n, self.L)); (al, be) = X.rec[0]
            out.append(X.theta * (al[0] * f[..., 0, 0] + be[1] * f[..., 1, 0]))
        return np.array(out)

    def temperatures(self, F):
        """T_a = mu_a theta, theta of the Juttner with the same <gamma - 1> (the kinetic temperature for data at rest)."""
        m, k = self.moments(F), self.kinetic(F)
        return np.array([[self.mu[a] * temperature_kinetic(e / n) for n, e in zip(np.ravel(m[a, 0]), np.ravel(k[a]))]
                         for a in range(self.S)]).reshape((self.S,) + np.shape(m[0, 0]))

    def entropy(self, F):
        """Per species H[g_a | n_a w_a] and the mass of the negative part of g_a; their sum over a is nonincreasing."""
        out = []
        for a, X in enumerate(self.X):
            g = perturbation(F[a].reshape(F[a].shape[:-1] + (self.n, self.L)) / self.n_dens[a])
            H, neg = entropy(X.grid, g); out.append((self.n_dens[a] * H, self.n_dens[a] * neg))
        return np.array(out)

    def juttner(self, a, T0, U=0.):
        """F of species a for a Juttner at temperature T0 (rest frame), drifting along z with four-velocity U, lab density n_a."""
        X, th0 = self.X[a], T0 / self.mu[a]; U0 = np.sqrt(1 + U * U)
        f = X.project(lambda r, mu: -(U0 * (np.sqrt(1 + r * r) - 1) - U * r * mu) / th0 + (np.sqrt(1 + r * r) - 1) / X.theta).ravel()
        return f * self.n_dens[a] / f[0]

    def evolve(self, F0, times, refine=1, h_max=.5, h_min=.01):
        """F at each of `times` (steps h_min, then 1% of t, at most h_max; divided by refine; for cold data, whose rates are large, h_min
        should scale like 1 / (largest rate)): ETDRK4 (juttner/evolve.py) on g = F - E, the linear part exact in the eigenvectors of D, symmetric in the
        inner product sum_a |F^a|^2 / n_a (the second variation of the entropy)."""
        E, N, S = self.equilibrium(), self.n * self.L, self.S
        s = np.repeat(np.sqrt(self.n_dens), N); D = self.linear() / s[:, None] * s[None, :]         # W^(1/2) D W^(-1/2), W = 1 / n
        self.asymmetry = abs(D - D.T).max() / abs(D).max()
        lam, V = np.linalg.eigh((D + D.T) / 2); self.rates = lam
        to = lambda g: V.T @ (g.reshape(S * N) / s)
        back = lambda y: (V @ y * s).reshape(S, N)
        quad = lambda y: to(self(back(y)))
        y, t, out = to(F0 - E), 0., [np.array(F0)]
        for end in times[1:]:
            m = int(np.ceil((end - t) / min(h_max, max(h_min, .01 * t)) * refine)); h = (end - t) / m; e = np.exp(-lam * h / 2)
            q, f1, f2, f3 = (h * c for c in etd_coefficients(-lam * h))
            for _ in range(m):
                Nu = quad(y); a_ = e * y + q * Nu; Na = quad(a_); b_ = e * y + q * Na; Nb = quad(b_)
                c_ = e * a_ + q * (2 * Nb - Nu); y = e * e * y + f1 * Nu + 2 * f2 * (Na + Nb) + f3 * quad(c_)
            out.append(back(y) + E); t = end
        return np.array(out)


def brute(Xp, Xq, n_x=None, n_t=None, n_c=121, n_b=None):
    """(Jp, Jq) as halves(), by a quadrature in all the angles (AxisymOperator._node, with the basis Xp at p and Xq at q): the
    independent check of the cross tensors. p outside, q split at the kink (theta_q x_q = theta_p x_p); one process, small sizes."""
    n, L = Xp.n, Xp.L; N = n * L
    n_x, n_t, n_b = n_x or 2 * n + 40, n_t or 2 * L + 6, n_b or 2 * L + 10
    ep_, eq_ = Xp.energy, Xq.energy
    xp, wp = roots_genlaguerre(n_x, .5); wp = wp * ep_.jacobian(xp) / Xp.Z; rp = ep_.r(xp)
    mp, wm = roots_legendre(n_t)
    u, wu = roots_legendre(n_x); u, wu = (u + 1) / 2, wu / 2
    yq, wy = roots_laguerre(n_x)
    s, ws = tanh_sinh(n_c); beta = 2 * np.pi * np.arange(n_b) / n_b
    sn = np.sqrt(s * (2 - s)); cb, sb = np.cos(beta), np.sin(beta)
    Jp, Jq = np.zeros((2, N, N, N))
    for a in range(n_x):
        cut = xp[a] * ep_.theta / eq_.theta
        xq = np.r_[cut * u**2, cut + yq]; rq = eq_.r(xq)
        dxq = np.r_[2 * cut * u * wu * np.exp(-xq[:n_x]), np.exp(-cut) * wy]
        wq = dxq * rq**2 * eq_.theta / eq_.slope(rq) / Xq.Z
        radp = Xp.radial(rp[a:a + 1]); A, B, C, xr = Xq.radial(rq); Bt = B - A * xr
        gp, gq = np.sqrt(1 + rp[a]**2), np.sqrt(1 + rq**2)
        for b in range(n_t):
            st = np.sqrt(1 - mp[b]**2)
            e_p, e1, e2 = np.array([st, 0, mp[b]]), np.array([mp[b], 0, -st]), np.array([0, 1., 0])
            side = sn[:, None, None] * (cb[:, None] * e1 + sb[:, None] * e2)[None]
            eq = ((1 - s)[:, None, None] * e_p + side).reshape(-1, 3)
            dpq = (s[:, None, None] * e_p - side).reshape(-1, 3)
            wang = (ws[:, None] * np.full(n_b, 2 * np.pi / n_b)).ravel()
            phi_p, Gr_p, Gz_p, _ = (v[0, 0] for v in Xp.basis(radp, np.array([mp[b]])))
            grad_p = Gr_p[None] * e_p[:, None] + Gz_p[None] * np.array([0, 0, 1.])[:, None]
            cc = np.repeat(1 - s, n_b); ssn = np.repeat(sn, n_b)
            y = (rp[a] - rq)[:, None, None] * e_p + rq[:, None, None] * dpq[None]
            y2 = (rp[a] - rq)[:, None]**2 + 2 * rp[a] * rq[:, None] * np.repeat(s, n_b)[None]
            rho = (y2 + (rp[a] * rq[:, None] * ssn[None])**2) / (gp * gq[:, None] + 1 + rp[a] * rq[:, None] * cc[None]); tau = rho + 2
            lam = (rho + 1)**2 / (gp * gq[:, None]) / (rho * tau)**1.5
            P = rp[a] * e_p; Qv = rq[:, None, None] * eq[None]
            wt = lam * wq[:, None] * wang[None]
            pe = (P @ eq.T)[None]
            Pq = (rho * tau)[..., None] * eq[None] - y * (pe - rq[:, None])[..., None] + rho[..., None] * (P * rq[:, None, None] + Qv * pe[..., None])
            Pz = (rho * tau)[..., None] * np.array([0, 0, 1.]) - y * y[..., 2:3] + rho[..., None] * (P * Qv[..., 2:3] + Qv * P[2])
            Pq *= wt[..., None]; Pz *= wt[..., None]
            kernel = {(0, 0): (eq[None] * Pq).sum(-1), (0, 1): (eq[None] * Pz).sum(-1), (1, 0): Pq[..., 2], (1, 1): Pz[..., 2]}
            Y, Dd = legendre(L, eq[:, 2]); E = np.arange(L)[:, None] * Y - eq[:, 2] * Dd
            test, trial = [(B, Y, 0), (C, E, 0), (C, Dd, 1)], [(Bt, Y, 0), (C, E, 0), (C, Dd, 1)]
            W, V = np.zeros((L, n, L, n)), np.zeros((3, L, n))
            for Ri, Ai, di in test:
                for Rr, Ar, dr in trial:
                    K = np.einsum('la,ra,ma->rlm', Ai, kernel[di, dr], Ar, optimize=True)
                    W += np.einsum('lkr,mjr,rlm->lkmj', Ri, Rr, K, optimize=True)
            for Rr, Ar, dr in trial:
                Sg = np.einsum('rac,ma->rcm', Pz if dr else Pq, Ar, optimize=True)
                V += np.einsum('mjr,rcm->cmj', Rr, Sg, optimize=True)
            W = W.transpose(1, 0, 3, 2).reshape(N, N); V = V.transpose(0, 2, 1).reshape(3, N)
            Phi = 2 * np.pi * wm[b] * wp[a] * phi_p
            Jp += np.einsum('s,ir->isr', Phi, grad_p.T @ V); Jq += np.einsum('s,ir->isr', Phi, W)
    return Jp, Jq
