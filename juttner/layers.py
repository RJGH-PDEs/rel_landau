"""The m = 0 tensor of juttner/axisym.py, built with vector spherical harmonics instead of a quadrature in all the angles
(paper/audit.md, item 8).

The method is that of the Coulomb paper (coulomb_landau/paper, Sec. "The quadrature" and its appendix; code coulomb_landau/landau/full.py),
which this file follows and does not import. Only one step changes.

For radii r_p, r_q fixed, the map  sigma(e') -> L[sigma](e) = int_S Phi(r_p e, r_q e') sigma(e') de'  commutes with rotations, because
Phi(Rp, Rq) = R Phi(p, q) R^T. So it maps the vector spherical harmonics of degree nu to themselves:
    L[V_nu] = vV V_nu + vW W_nu,   L[W_nu] = wV V_nu + wW W_nu,   L[X_nu] = xX X_nu,
    V = grad_S Y - (nu + 1) Y e,  W = grad_S Y + nu Y e,  X = e x grad_S Y
(V, W and X have opposite parity, and Phi(-p, -q) = Phi(p, q), so X does not mix with V, W). For the Coulomb kernel the coefficients
are known in closed form (powers of r_p / r_q), and xX = 0, so the Coulomb code has no X. Here xX != 0, and X enters through the
x component of J_q: sigma_x has a part on the X built from sin(phi) harmonics. Here they are 1D integrals: L[.] is evaluated at the north pole on
m = 0 fields (radial part) and on m = 1 fields (tangential part), so the integral over e' is one in s = 1 - e_z.e' (tanh-sinh, for the
singularity at p = q) and a trapezoid rule in the azimuth, which is exact (low trigonometric degree). Cost: one pass over the
radial pairs (r_p, r_q) and the degrees nu, instead of the angles of p and q for every pair of degrees.

The rest is the Coulomb paper's assembly: J = J_p - J_q, J_p in closed form with the Gaunt integrals G0 = int Y_i Y_s Y_r and
G1 = int Y_s grad_S Y_i . grad_S Y_r; J_q through the coefficients of sigma_j = d_j phi_i F_r on V_nu, W_nu, X_nu; then the radial sums, first over the inner radius for each outer one
(experiments/juttner_table/README.md: this order is what makes the build fast).
Radial nodes and basis are those of juttner/axisym.py (x_p by Gauss-Laguerre, x_q split at x_p). parts() allows a different basis at
p and at q (two species, juttner/species.py)."""
import numpy as np
from numpy.polynomial.legendre import leggauss

from juttner.harmonics import legendre, triples
from juttner.round import inner_rule, kernel_scalars, outer_rule, tanh_sinh


class Sphere:
    """Integrals over the sphere for m = 0, with Y_l = sqrt(2l + 1) P_l (the harmonics of juttner/axisym.py). After the class Angular of
    coulomb_landau/landau/full.py."""

    def __init__(self, L, M=8):
        x, w = leggauss(2 * L + 4); ph = 2 * np.pi * np.arange(M) / M
        z, ph = np.repeat(x, M), np.tile(ph, len(x)); s = np.sqrt(1 - z * z)
        self.w = np.repeat(w, M) * 2 * np.pi / M
        e = np.stack([s * np.cos(ph), s * np.sin(ph), z], -1)
        that = np.stack([z * np.cos(ph), z * np.sin(ph), -s], -1)
        phat = np.stack([-np.sin(ph), np.cos(ph), 0 * ph], -1)
        N = self.N = 2 * L + 2                                  # VSH degrees 0 .. N-1
        P, dP, ddP = legendre(N + 1, z)
        c = np.sqrt(2 * np.arange(L) + 1)[:, None]
        self.Y = c * P[:L]
        self.grad = (-s * c * dP[:L])[..., None] * that          # surface gradient
        self.e = e
        self.V, self.W, self.nV, self.nW = [], [], [], []
        nu = np.arange(N)[:, None, None]
        for y, g in ((P[:N], (-s * dP[:N])[..., None] * that),                                    # azimuthal part 1 (z component)
                     (s * dP[:N] * np.cos(ph), ((z * dP[:N] - s * s * ddP[:N]) * np.cos(ph))[..., None] * that
                      - (dP[:N] * np.sin(ph))[..., None] * phat)):                                 # and cos(phi) (x component)
            V, W = g - (nu + 1) * y[..., None] * e, g + nu * y[..., None] * e
            nV, nW = (np.einsum('e,kei,kei->k', self.w, F, F) for F in (V, W))
            self.V.append(V); self.W.append(W)
            self.nV.append(np.where(nV > 1e-12, nV, np.inf)); self.nW.append(np.where(nW > 1e-12, nW, np.inf))
        X = ((z * dP[:N] - s * s * ddP[:N]) * np.sin(ph))[..., None] * phat - (dP[:N] * np.cos(ph))[..., None] * that   # e x grad_S(sin(theta) P' sin(phi))
        nX = np.einsum('e,kei,kei->k', self.w, X, X); self.X, self.nX = X, np.where(nX > 1e-12, nX, np.inf)
        self.FX = np.einsum('e,le,ke->lk', self.w, self.Y, X[..., 0])
        j = ((0, 2), (1, 0))                                    # (azimuthal part, Cartesian component)
        self.FV = [np.einsum('e,le,ke->lk', self.w, self.Y, self.V[a][..., c_]) for a, c_ in j]
        self.FW = [np.einsum('e,le,ke->lk', self.w, self.Y, self.W[a][..., c_]) for a, c_ in j]

    def fields(self, li, lr):
        """Coefficients of (grad phi_i)_j F_r on V_nu, W_nu: lists over j = z, x of [part of grad phi_i, part of F_r, nu]."""
        xi = np.stack([self.Y[li][:, None] * self.e, self.grad[li]])
        Ga = np.stack([self.Y[lr][:, None] * self.e, self.grad[lr]])
        out = []
        for a, c in ((0, 2), (1, 0)):
            T = (self.w[:, None] * xi[:, None, :, c, None] * Ga[None]).reshape(4, -1)
            out.append([(T @ F[a].reshape(self.N, -1).T / norm[a]).reshape(2, 2, -1)
                        for F, norm in ((self.V, self.nV), (self.W, self.nW))])
            if c == 0:                                          # x component: its part on X (sin type)
                out[-1].append((T @ self.X.reshape(self.N, -1).T / self.nX).reshape(2, 2, -1))
        return out


def layer(rp, rq, N, n_c=121, M=8):
    """The coefficients vV, vW, wV, wW, xX [nu, pair] of L (top of this file) for the relativistic kernel at the radial pairs (rp, rq) (1D arrays of the same length), nu < N."""
    s, ws = tanh_sinh(n_c); z, sn = 1 - s, np.sqrt(s * (2 - s))
    b = 2 * np.pi * np.arange(M) / M; cb, sb = np.cos(b), np.sin(b); wang = ws[:, None] * np.full(M, 2 * np.pi / M)   # [c, b]
    ep = np.stack(np.broadcast_arrays(sn[:, None] * cb, sn[:, None] * sb, z[:, None]), -1)                           # e' [c, b, 3]
    th = np.stack(np.broadcast_arrays(z[:, None] * cb, z[:, None] * sb, -sn[:, None] + 0 * cb), -1)                  # theta hat
    bh = np.stack(np.broadcast_arrays(-sb + 0 * sn[:, None], cb + 0 * sn[:, None], 0 * sn[:, None] + 0 * cb), -1)   # azimuth hat
    P, D, DD = legendre(N, z)                                                                                     # [nu, c]
    nu = np.arange(N)[:, None, None, None]
    g0 = (-sn * D)[:, :, None, None] * th[None]                                     # grad_S P_nu(z), m = 0      [nu, c, b, 3]
    y0 = P[:, :, None, None] + 0 * cb[:, None]
    g1 = ((z * D - sn * sn * DD)[:, :, None, None] * cb[:, None] * th[None]) - (D[:, :, None, None] * sb[:, None] * bh[None])
    y1 = (sn * D)[:, :, None, None] * cb[:, None]                                   # Y = sin(theta) P_nu'(z) cos(beta), m = 1
    x1 = ((z * D - sn * sn * DD)[:, :, None, None] * sb[:, None] * bh[None]) - (D[:, :, None, None] * cb[:, None] * th[None])
    fields = [g0 - (nu + 1) * y0 * ep, g0 + nu * y0 * ep, g1 - (nu + 1) * y1 * ep, g1 + nu * y1 * ep, x1]   # V0, W0, V1, W1, X (sin type)

    R, Rq = rp[:, None, None], rq[:, None, None]
    y = np.stack(np.broadcast_arrays(-Rq * sn[:, None] * cb, -Rq * sn[:, None] * sb, R - Rq * z[:, None]), -1)       # p - q, [pair, c, b, 3]
    rho, rho_tau, lam = kernel_scalars(R, Rq, s[:, None]); lam = lam * wang                                         # with the angular weights
    q = Rq[..., None] * ep[None]; pr = R[..., None]                                                                 # p = r_p e_z
    # rows z and x of Phi: Phi_ck = Lambda [rho tau delta_ck - y_c y_k + rho (p_c q_k + q_c p_k)]
    I = np.eye(3)
    row = lambda c: lam[..., None] * (rho_tau[..., None] * I[c] - y[..., c:c + 1] * y
                                      + rho[..., None] * ((pr * q if c == 2 else 0) + q[..., c:c + 1] * pr * I[2]))
    Kz, Kx = row(2), row(0)                                                                                          # [pair, c, b, 3]
    flat = lambda K: K.reshape(len(rp), -1)
    t = [flat(K) @ F.reshape(N, -1).T for K, F in ((Kz, fields[0]), (Kz, fields[1]), (Kx, fields[2]), (Kx, fields[3]), (Kx, fields[4]))]
    tV0, tW0, tV1, tW1, tX = (v.T for v in t)                                     # [nu, pair]
    d1 = (np.arange(N) * (np.arange(N) + 1) / 2)[:, None]                                                           # P_nu'(1)
    n_ = np.arange(N)[:, None]
    out = []
    for t0, t1 in ((tV0, tV1), (tW0, tW1)):
        S = np.where(d1 > 0, t1 / np.where(d1 > 0, d1, 1), 0)                   # (V or W coefficient sum) from the tangential part
        cW = (t0 + (n_ + 1) * S) / (2 * n_ + 1)                                  # -(nu + 1) cV + nu cW = t0,  cV + cW = S
        cV = S - cW
        out.append((cV, cW))
    (vV, vW), (wV, wW) = out
    xX = np.where(d1 > 0, -tX / np.where(d1 > 0, d1, 1), 0)                     # X(pole) = -P_nu'(1) e_x
    vV[0], vW[0], wV[0], wW[0] = -tV0[0], 0, 0, 0                               # nu = 0: V_0 = -e, W_0 = 0 = X_0
    return vV, vW, wV, wW, xX


def pairs(Xo, Xi, n_x):
    """Radial pairs (r_o, r_i) and weights w_o r_o^2 dr_o w_i r_i^2 dr_i, the outer variable of the basis Xo, the inner of Xi.
    The inner radius is split at the kink |u_i| = |u_o|, i.e. theta_i x_i = theta_o x_o."""
    xo, ro, wo = outer_rule(Xo.energy, Xo.Z, n_x); _, ri, wi = inner_rule(Xi.energy, Xi.Z, xo * (Xo.theta / Xi.theta), n_x)
    return np.repeat(ro, 2 * n_x), ri.ravel(), np.repeat(wo, 2 * n_x) * wi.ravel()


def parts(Xp, Xq, n_x=None, n_c=121, M=8):
    """raw(l_i, l_s, l_r) -> (Jp, Jq) [k_i, k_s, k_r], the two halves of the weak form with psi_s of the basis Xp at p and
    grad psi_r of the basis Xq at q:
        Jp = int int psi_s(p) grad psi_r(q) . Phi(p, q) grad phi_i(p),   phi_i of Xp,
        Jq = int int psi_s(p) grad psi_r(q) . Phi(p, q) grad phi_i(q),   phi_i of Xq.
    One basis: T = Jp - Jq (assemble below). Two species (juttner/species.py): Jp is P^{ab} and Jq is R^{ba} of
    (species, eq:ode), a = the species of Xp, b = that of Xq. The radial rule has the heavier species (smaller theta) outside."""
    n, L = Xp.n, Xp.L; n_x = n_x or 2 * n + 40
    p_out = Xp.theta <= Xq.theta
    ro, ri, Wt = pairs(Xp, Xq, n_x) if p_out else pairs(Xq, Xp, n_x)
    first = np.flatnonzero(np.r_[True, np.diff(ro) != 0]); size = np.diff(np.r_[first, len(ro)])     # the pairs of each outer radius
    o, m = len(first), size.max(); at = np.arange(m); k = (first[:, None] + np.minimum(at, size[:, None] - 1)).ravel()
    ro, ri, W = ro[k], ri[k], (Wt[k].reshape(o, m) * (at < size[:, None]))[:, None]    # o outer radii, m inner ones for each (weight 0 where a rule has fewer: paper/audit)
    rp, rq = (ro, ri) if p_out else (ri, ro)
    N = 2 * L + 2
    vV, vW, wV, wW, xX = (np.concatenate(v, 1) for v in zip(*[layer(rp[j:j + 2 * n_x], rq[j:j + 2 * n_x], N, n_c, M)
                                                           for j in range(0, len(rp), 2 * n_x)]))
    A, B, C, xr = Xp.radial(rp); Aq, Bq, Cq, xrq = Xq.radial(rq)                  # [l, k, pair]
    ls_ = np.arange(L)[:, None, None]
    outer = lambda Z: Z[..., ::m].transpose(0, 2, 1)                               # [l, outer, k]
    inner = lambda Z: np.ascontiguousarray(Z.reshape(L, n, o, m).transpose(0, 2, 1, 3))    # [l, outer, k, inner]
    at_p, at_q = (outer, inner) if p_out else (inner, outer)
    A_p, dR_p, Rr_p = at_p(A), at_p(B + ls_ * C), at_p(C)                           # R, R', R / r at p (R = A)
    dR = Bq + ls_ * Cq
    a_q, b_q, dR_q, Rr_q = at_q(dR - Aq * xrq), at_q(Cq), at_q(dR), at_q(Cq)       # F_r = a Y e + b grad_S Y  (trial gradient / w); R', R / r
    del A, B, C, Aq, Bq, Cq, dR
    ang = Sphere(L, M); coef = {}
    T = lambda Z: Z.swapaxes(-1, -2)
    last = lambda X, Y: (X.reshape(o, -1).T @ Y).reshape(n, n, n)                   # the sum over the outer radius: [o, k1, k2], [o, k3] -> [k1, k2, k3]
    pot = {}                                                                         # l_r -> what J_p needs of L[F_r]

    def potential(lr):
        """L[F_r] = cV V + cW W has the radial part e0 = l cW - (l + 1) cV and the tangential part e1 = cV + cW (l = l_r). With r_q inside:
        e0 and e1 for each k_r, integrated over r_q. With r_q outside: their factors of a and b, [(e0, e1), (a, b)], at the pairs."""
        if lr not in pot:
            vv, vw, wv, ww = (v[lr].reshape(o, 1, m) for v in (vV, vW, wV, wW)); c = 1 / (2 * lr + 1)
            cVa, cVb = -c * vv + c * wv, lr * c * vv + (lr + 1) * c * wv      # cV = a cVa + b cVb
            cWa, cWb = -c * vw + c * ww, lr * c * vw + (lr + 1) * c * ww
            e = ((lr * cWa - (lr + 1) * cVa, lr * cWb - (lr + 1) * cVb), (cVa + cWa, cVb + cWb))
            pot[lr] = [((a_q[lr] * ea + b_q[lr] * eb) * W).sum(-1) for ea, eb in e] if p_out else e
        return pot[lr]

    def raw(li, ls, lr):
        """J_p and J_q: the angles, the sum over the inner radius, and then the outer one."""
        if (li, lr) not in coef:
            coef[li, lr] = ang.fields(li, lr)
        G0 = np.sum(ang.w * ang.Y[li] * ang.Y[ls] * ang.Y[lr])
        G1 = np.sum(ang.w * np.einsum('ei,ei->e', ang.grad[li], ang.grad[lr]) * ang.Y[ls])
        S = 0                                                                       # [part of grad phi_i, part of F_r, pair]
        for (CV, CW, *CX), FV, FW, twice in zip(coef[li, lr], ang.FV, ang.FW, (1, 2)):       # y counts as x
            up, dn = ls + 1, ls - 1                                                 # Y_s sees only V_(l_s - 1), W_(l_s + 1) and X_(l_s): the degrees of their components
            S = S + twice * FW[ls, up] * (CV[..., up, None] * vW[up] + CW[..., up, None] * wW[up])
            if ls:
                S = S + twice * FV[ls, dn] * (CV[..., dn, None] * vV[dn] + CW[..., dn, None] * wV[dn])
            if CX:
                S = S + twice * ang.FX[ls, ls] * CX[0][..., ls, None] * xX[ls]
        S = S.reshape(2, 2, o, 1, m) * W
        a, b, tests = a_q[lr], b_q[lr], (dR_q[li], Rr_q[li]); e0, e1 = potential(lr)
        if p_out:                                                                   # inside: r_q, with k_i (J_q) and k_r
            Jp = G0 * dR_p[li][:, :, None] * e0[:, None] + G1 * Rr_p[li][:, :, None] * e1[:, None]
            Jq = sum(t @ T(a * S[u, 0] + b * S[u, 1]) for u, t in enumerate(tests))
            return tuple(last(J, A_p[ls]).transpose(0, 2, 1) for J in (Jp, Jq))
        AW = T(A_p[ls] * W)                                                         # inside: r_p, with k_s and k_i (J_p)
        Jp = sum(last((G0 * e0[v] * dR_p[li] + G1 * e1[v] * Rr_p[li]) @ AW, f) for v, f in enumerate((a, b)))
        Jq = 0
        for u, t in enumerate(tests):
            for v, f in enumerate((a, b)):
                Jq = Jq + last(t[:, :, None] * (S[u, v] @ T(A_p[ls])), f)
        return Jp, Jq

    return raw


def assemble(X, n_x=None, n_c=121, M=8, blocks=False):
    """The tensor T[i, s, r] of juttner/axisym.py, by vector spherical harmonics. X: an AxisymOperator (its basis).
    blocks = False: dense, flat index k L + l, as computed (not yet symmetric in (s, r)). blocks = True: only what juttner/full.py
    stores, {(l_i, l_s, l_r): [k_i, k_s, k_r]} for the allowed triples with l_s >= l_r, symmetric in (s, r), invariant rows set to 0,
    and the size of those rows before (relative): about 1/8 of the dense memory, the rest is never formed."""
    n, L = X.n, X.L
    halves = parts(X, X, n_x, n_c, M)

    def raw(li, ls, lr):
        Jp, Jq = halves(li, ls, lr)
        return Jp - Jq

    if not blocks:
        T = np.zeros((n, L, n, L, n, L))                                            # [k_i, l_i, k_s, l_s, k_r, l_r]
        for li, ls, lr in triples(L):
            T[:, li, :, ls, :, lr] = raw(li, ls, lr)
        return T.reshape(n * L, n * L, n * L)
    out, top, inv = {}, 0., 0.
    for li, ls, lr in triples(L, half=True):
        Q = raw(li, ls, lr)
        Q += Q.transpose(0, 2, 1) if ls == lr else raw(li, lr, ls).transpose(0, 2, 1); Q /= 2
        top = max(top, abs(Q).max())
        rows = (0, 1) if li == 0 else (0,) if li == 1 else ()                       # 1, gamma (l = 0) and p_z (l = 1)
        for k in rows:
            inv = max(inv, abs(Q[k]).max()); Q[k] = 0
        out[li, ls, lr] = Q
    return out, inv / top
