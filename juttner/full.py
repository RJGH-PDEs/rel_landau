"""The relativistic Landau operator for general data (all l and m), Jüttner basis, stored through its factorisation:

  Q[(k_i,l_i,m_i), (k_s,l_s,m_s), (k_r,l_r,m_r)] = A[l_i,l_s,l_r][k_i,k_s,k_r] * G[(l_i,m_i), (l_s,m_s), (l_r,m_r)],

G the integral of three real spherical harmonics. This is Section 2.4 of the Coulomb paper (coulomb_landau/paper, sections/scheme.tex,
"Rotations: what has to be stored"), after Hanke and Torrilhon (2023, eqs. 33 and 35); it holds because the operator commutes with
rotations and the radial part of a basis function depends only on (k, l). A is the m = 0 tensor of juttner/axisym.py divided by G at
m = 0 (paper, eq. A). The storage (A for l_s >= l_r, G without its zeros), the product and the linear part are copied from the Coulomb
code (coulomb_landau, landau/full.py: sparse_gaunt, Coulomb.__call__, Coulomb.linearized), which this package does not import.

Basis: phi_{k,l,m} = c_l P_k^(l)(x) |p|^l Yhat_{l,m}(e), Yhat = sqrt(4 pi) Y with Y the real harmonics orthonormal on the sphere
(so Yhat_{l,0} = sqrt(2l+1) P_l, as in axisym.py, and phi_000 = 1); psi = w phi, w the Jüttner at theta; mass matrix 1. Coefficients
f[k, l^2 + l + m], columns as in the Coulomb code. Invariants: phi_000 = 1, phi_100 linear in gamma, and
phi_{0,1,m} = s1 (-p_x, -p_y, p_z) for m = 1, -1, 0 (Condon-Shortley phase of lpmv), s1 = c_1 sqrt(3)."""
import numpy as np
import scipy.sparse as sparse
from numpy.polynomial.legendre import leggauss
from scipy.special import eval_legendre, gammaln, lpmv

from juttner.axisym import AxisymOperator
from juttner.round import roots_genlaguerre


def harmonic_constant(l, m):
    """Of the real harmonic Y_{l,m} = c P_l^|m|(cos theta) (cos m phi or sin |m| phi), orthonormal on the sphere (Coulomb code)."""
    a = abs(m)
    c = np.sqrt((2 * l + 1) / (4 * np.pi) * np.exp(gammaln(l - a + 1) - gammaln(l + a + 1)))
    return c * np.sqrt(2) if m else c


def harmonics(L, z, ph):
    """Yhat_{l,m} = sqrt(4 pi) Y_{l,m} at directions (z = cos theta, phi): [l^2 + l + m, ...]. The associated Legendre functions of lpmv
    (Condon-Shortley phase) by their recurrence in l at fixed m, all points at once (lpmv one (l, m) at a time was most of the plotting time)."""
    z, ph = np.asarray(z, float), np.asarray(ph, float); s = np.sqrt(np.maximum(0, 1 - z * z))
    out = np.empty((L * L,) + z.shape); Pmm = np.ones_like(z)
    for m in range(L):
        if m:
            Pmm = -(2 * m - 1) * s * Pmm                                     # P_m^m = (-1)^m (2m-1)!! (1 - z^2)^(m/2)
        a, b = Pmm, None
        for l in range(m, L):
            if l == m + 1:
                a, b = z * (2 * m + 1) * Pmm, a
            elif l > m + 1:
                a, b = ((2 * l - 1) * z * a - (l + m - 1) * b) / (l - m), a
            c = np.sqrt(4 * np.pi) * harmonic_constant(l, m)
            out[l * l + l + m] = c * a * np.cos(m * ph)
            if m:
                out[l * l + l - m] = np.sqrt(4 * np.pi) * harmonic_constant(l, -m) * a * np.sin(m * ph)
    return out


def allowed(li, ls, lr):
    return (li + ls + lr) % 2 == 0 and abs(ls - lr) <= li <= ls + lr


def sparse_gaunt(L):
    """{(l_i, l_s, l_r): csr matrix [(m_i, m_s), m_r]} of the integrals of three real orthonormal harmonics, l_s >= l_r (Coulomb code)."""
    x, w = leggauss(2 * L); M = 4 * L; phi = 2 * np.pi * np.arange(M) / M
    Y = [np.array([harmonic_constant(l, m) * lpmv(abs(m), l, x) for m in range(-l, l + 1)]) for l in range(L)]
    trig = np.array([np.cos(m * phi) if m >= 0 else np.sin(-m * phi) for m in range(1 - L, L)])
    T = np.einsum('ax,bx,cx->abc', trig, trig, trig, optimize=True) * 2 * np.pi / M
    T[abs(T) < 1e-12] = 0
    out = {}
    for i, s, r in ((i, s, r) for i in range(L) for s in range(L) for r in range(s + 1) if allowed(i, s, r)):
        block = T[L - 1 - i:L + i, L - 1 - s:L + s, L - 1 - r:L + r]
        a, b, c = np.nonzero(block)
        v = np.einsum('zx,zx,zx,x->z', Y[i][a], Y[s][b], Y[r][c], w) * block[a, b, c]
        keep = abs(v) > 1e-13
        out[i, s, r] = sparse.csr_matrix((v[keep], (a[keep] * (2 * s + 1) + b[keep], c[keep])), shape=((2 * i + 1) * (2 * s + 1), 2 * r + 1))
    return out


class FullOperator:
    """Q(f, f) = df/dt for f[k, l^2 + l + m], k < n, l < L; the interface of RoundOperator and AxisymOperator (juttner/evolve.py).
    The keyword arguments go to AxisymOperator (quadrature nodes, workers). assemble = False builds the basis only."""

    def __init__(self, n, L, theta=1., assemble=True, **nodes):
        dense = nodes.pop('dense', nodes.get('builder', 'layers') != 'layers')       # layers: the blocks only, no dense m = 0 tensor
        self.axi = X = AxisymOperator(n, L, theta, assemble=assemble, dense=dense, **nodes)
        self.n, self.L, self.theta, self.energy = n, L, theta, X.energy
        self.degrees = np.array([l for l in range(L) for _ in range(2 * l + 1)])          # l of each column of f
        if not assemble:                                                                    # the basis only (to plot saved runs)
            self.grid = Grid(self); return
        self.G = sparse_gaunt(L)
        x, w = leggauss(2 * L)
        Y0 = np.array([harmonic_constant(l, 0) * eval_legendre(l, x) for l in range(L)])
        G0 = lambda i, s, r: 2 * np.pi * np.sum(w * Y0[i] * Y0[s] * Y0[r])                   # G at m = 0
        if dense:
            self.A = {(i, s, r): X.Q[:, i, :, s, :, r] / G0(i, s, r) for (i, s, r) in self.G}   # X.Q is symmetric in (s, r), invariant rows 0
        else:
            self.A = X.blocks                                                                 # the same blocks, computed alone
            for (i, s, r) in self.G:
                self.A[i, s, r] /= G0(i, s, r)
            del X.blocks
        self.residual = X.residual
        self.grid = Grid(self)

    def __call__(self, f, g=None):
        """Q(f, f), or the symmetric bilinear form (Q(f, g) + Q(g, f)) / 2 (Coulomb code, Coulomb.__call__)."""
        if g is not None:
            return (self(f + g) - self(f - g)) / 4
        n, out = self.n, np.zeros_like(f)
        F = [f[:, l * l:(l + 1)**2] for l in range(self.L)]
        for (i, s, r), A in self.A.items():
            X = (self.G[i, s, r] @ F[r].T).reshape(2 * i + 1, 2 * s + 1, n)             # [m_i, m_s, k_r]
            P = np.matmul(F[s][None], X).reshape(2 * i + 1, -1)                         # [m_i, (k_s, k_r)]
            out[:, i * i:(i + 1)**2] += (1 if s == r else 2) * (A.reshape(n, -1) @ P.T)
        return out

    def linearized(self, l):
        """Matrix of g -> -(Q(w, g) + Q(g, w)) on the modes (k, l, m), any m; w = psi_000 (Coulomb code, Coulomb.linearized)."""
        return -2 * self.A[l, l, 0][:, :, 0] * harmonic_constant(0, 0)

    def moments(self, f):
        """Mass, momentum (x, y, z) and energy, exact from the coefficients of 1, p and gamma."""
        a, b = self.axi.rec[0]; s1 = self.axi.scale[1] * np.sqrt(3)
        mass, energy = f[..., 0, 0], f[..., 0, 0] * (1 + self.theta * a[0]) + self.theta * b[1] * f[..., 1, 0]
        return mass, np.stack([-f[..., 0, 3], -f[..., 0, 1], f[..., 0, 2]], -1) / s1, energy

    def ratio_at(self, f, p):
        """f / w = sum f_j phi_j at points p [..., 3]."""
        r = np.sqrt((p * p).sum(-1)); z = np.where(r > 0, p[..., 2] / np.maximum(r, 1e-300), 1); ph = np.arctan2(p[..., 1], p[..., 0])
        R = self.axi.radial(r.ravel())[0]                                                  # [l, k, point]
        Y = harmonics(self.L, z.ravel(), ph.ravel())                                       # [column, point]
        out = 0
        for l in range(self.L):                                                            # sum over m first, then k: no [column, k, point]
            cols = slice(l * l, (l + 1)**2)
            out = out + np.einsum('...kp,kp->...p', f[..., cols] @ Y[cols], R[l], optimize=True)
        return out.reshape(f.shape[:-2] + r.shape)


class Grid:
    """Diagnostics and projection (as the Coulomb code's FullGrid): Gauss-Laguerre in x = (gamma - 1) / theta (alpha = 1/2, n_r nodes),
    Gauss-Legendre in cos theta times the trapezoid rule in phi."""

    def __init__(self, X, n_ang=None, n_r=160):
        L = X.L; n_ang = n_ang or 4 * L + 24                     # 2 L + 16 aliases 1e-6 into the projection of beams
        x, wx = roots_genlaguerre(n_r, .5)                       # radial rule of juttner/axisym.py, with fewer nodes (memory)
        self.x, self.m = x, wx * X.energy.jacobian(x) * 4 * np.pi / X.axi.Z
        z, wz = leggauss(n_ang // 2 + 4); ph = 2 * np.pi * np.arange(n_ang) / n_ang
        z, ph = (a.ravel() for a in np.meshgrid(z, ph, indexing='ij'))
        self.z, self.ph, self.wa = z, ph, np.repeat(wz, n_ang) / n_ang / 2                 # mean over the sphere
        self.r = X.energy.r(self.x)
        self.R = X.axi.radial(self.r)[0][X.degrees]                                        # [column, k, r]
        self.Y = harmonics(L, z, ph)                                                       # [column, angle]
        self.m2 = self.m[:, None] * self.wa[None]

    def points(self):
        s = np.sqrt(1 - self.z**2)
        return self.r[:, None, None] * np.stack([s * np.cos(self.ph), s * np.sin(self.ph), self.z], -1)[None]   # [r, angle, 3]

    def ratio(self, g):
        """h = sum g_j phi_j on the grid, [..., r, angle]."""
        return np.einsum('...kc,ckr,ca->...ra', g, self.R, self.Y, optimize=True)

    def mean(self, v):
        return (v * self.m2).sum((-2, -1))

    def weighted(self, log_v):
        with np.errstate(divide='ignore'):
            return np.exp(np.log(self.m)[:, None] + log_v)

    def project(self, log_ratio):
        """f_j = int f phi_j dp from log(f / w) at the grid points [r, angle, 3] -> [r, angle]."""
        F = self.weighted(log_ratio(self.points())) * self.wa[None]
        return np.einsum('ra,ckr,ca->kc', F, self.R, self.Y, optimize=True)
