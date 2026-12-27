"""The m = 0 tensor built as the note describes it (docs/notes/juttner_note, Section "Quadrature"; formulas in assembly_detail.tex there):
the five numbers of table.py, T = Jp - Jq, and in Jq only the degrees that contribute, l_s - 1 and l_s + 1 for the radial and gradient fields
and l_s for X. For each r_p the integral over r_q is done first. One basis (not two species). Nothing in juttner/ uses this file."""
import numpy as np

from juttner.harmonics import legendre
from juttner.layers import pairs
from table import five


class Angles:
    """Integrals over the sphere, with Y_l = sqrt(2l + 1) P_l. Jq needs the Cartesian components z and x (y gives the same as x): the field
    b_z has order m = 0, b_x has order 1 (cos type; its X part is of sin type)."""

    def __init__(self, L, N, M=8):
        x, w = np.polynomial.legendre.leggauss((2 * L + N) // 2 + 3); b = 2 * np.pi * np.arange(M) / M   # exact: degree <= 2 L + N + 1
        z, b = np.repeat(x, M), np.tile(b, len(x)); s = np.sqrt(1 - z * z); cb, sb = np.cos(b), np.sin(b)
        w = np.repeat(w, M) * 2 * np.pi / M; m = max(N, L)
        e, th, ph = (np.stack(v, -1) for v in ((s * cb, s * sb, z), (z * cb, z * sb, -s), (-sb, cb, 0 * b)))
        P, D, DD = legendre(m, z); g = z * D - s * s * DD; c = np.sqrt(2 * np.arange(L) + 1)[:, None]
        Y, dY = c * P[:L], (-s * c * D[:L])[..., None] * th
        P, D, g = P[:N], D[:N], g[:N]
        fields = np.stack([P[..., None] * e, (-s * D)[..., None] * th,                                     # m = 0: radial, gradient
                           (s * D * cb)[..., None] * e, (g * cb)[..., None] * th - (D * sb)[..., None] * ph,     # m = 1, cos type
                           (g * sb)[..., None] * ph - (D * cb)[..., None] * th])                                 # X of the sin type
        norm = np.einsum('p,tnpc,tnpc->tn', w, fields, fields); norm = np.where(norm > 1e-12, norm, np.inf)
        comp = np.array([2, 2, 0, 0, 0])                                                                    # the component a of each family
        two = np.stack([Y[..., None] * e, dY])                                                              # the two parts of a gradient [u, l, p, 3]
        self.b = np.empty((L, L, 2, 2, 5, N))                                                               # b_a on each field [li, lj, u, v, t, nu]
        for t, a in enumerate(comp):
            F = (fields[t] / norm[t][:, None, None] * w[:, None]).reshape(N, -1).T                        # [(p, c), nu]
            for li in range(L):
                B = two[:, li, :, a][:, None, None, :, None] * two[None]                                    # [u, v, lj, p, c]
                self.b[li, :, :, :, t] = (B.reshape(4 * L, -1) @ F).reshape(2, 2, L, N).transpose(2, 0, 1, 3)
        self.r = np.stack([np.einsum('p,lp,np->ln', w, Y, fields[t][..., a]) for t, a in enumerate(comp)], 1)    # int Y_s e_a . field [ls, t, nu]
        self.r[:, 2:] *= 2                                                                                  # x and y
        self.G0 = np.einsum('p,ip,sp,jp->isj', w, Y, Y, Y, optimize=True)

    def product(self, li, ls, lj):
        """[u, v, n, nu]: the factors of a_1 .. a_5 in Jq; u, v = radial or gradient part of grad phi_i, grad psi_j."""
        b, r = self.b[li, lj], self.r[ls]
        both = lambda i, o: b[:, :, i] * r[o] + b[:, :, i + 2] * r[o + 2]
        return np.stack([both(0, 0), both(1, 0), both(0, 1), both(1, 1), b[:, :, 4] * r[4]], 2)


def parts(Xp, Xq=None, n_x=None, n_c=121, M=8, every=False):
    """raw(l_i, l_s, l_j) -> (T, 0) [k_i, k_s, k_j] with T = Jp - Jq, so that juttner.layers.assemble can use it in place of layers.parts.
    every = True: keep all the degrees in Jq, as layers.py does (to measure what leaving them out saves)."""
    X = Xp; assert Xq is None or Xq is Xp, 'one basis only'
    n, L = X.n, X.L; N = 2 * L + 2 if every else L + 1
    rp, rq, W = pairs(X, X, n_x or 2 * n + 40)
    a = np.concatenate([np.array(five(rp[j:j + 4096], rq[j:j + 4096], N, n_c)) for j in range(0, len(rp), 4096)], 2)    # [n, nu, pair]
    A, B, C, _ = X.radial(rp); Aq, Bq, Cq, xr = X.radial(rq); l = np.arange(L)[:, None, None]
    xp, dq = (B + l * C, C), Bq + l * Cq; xq, chi = (dq, Cq), (dq - Aq * xr, Cq)                            # (xi', xi / r) at p, at q; (chi', chi / r) at q
    m = 2 * (n_x or 2 * n + 40); o = len(rp) // m                                                           # o radii r_p, m radii r_q for each
    S = Angles(L, N, M); flat = a.reshape(5 * N, o, m); nu = np.arange(N); keep, some = [], []
    for ls in range(L):
        k = np.ones((5, N), bool)
        if not every:
            k[:4] = abs(nu - ls) == 1; k[4] = nu == ls
        keep.append(np.flatnonzero(k)); some.append(None if every else flat[keep[-1]].reshape(len(keep[-1]), -1))
    flat = flat.reshape(5 * N, -1)
    at_p = lambda Z: Z[..., ::m]                                                                            # [l, k, r_p]: the same for all the r_q
    As, x0, x1 = at_p(A), at_p(xp[0]), at_p(xp[1])
    fold = lambda Z: np.ascontiguousarray(Z.reshape(L, n, o, m).transpose(0, 2, 3, 1))                      # [l, r_p, r_q, k]
    f0, f1 = (np.einsum('ljt,lt->ljt', chi[0], a[u, :L] * W) + np.einsum('ljt,lt->ljt', chi[1], a[u + 1, :L] * W) for u in (0, 2))
    f0, f1 = (f.reshape(L, n, o, m).sum(-1).transpose(0, 2, 1) for f in (f0, f1))                           # Jp: L[grad psi_j], integrated over r_q [l, r_p, k]
    F, H = fold(chi[0] * W), fold(chi[1] * W); q0, q1 = (np.ascontiguousarray(fold(x).swapaxes(2, 3)) for x in xq)    # q: [l, r_p, k, r_q]
    x0, x1 = (x.transpose(0, 2, 1) for x in (x0, x1)); del A, B, C, Aq, Bq, Cq

    def raw(li, ls, lj):
        """For each r_p the integral over r_q, [r_p, k_i, k_j]; then the integral over r_p."""
        G0 = S.G0[li, ls, lj]; G1 = (li * (li + 1) + lj * (lj + 1) - ls * (ls + 1)) / 2 * G0
        K = (S.product(li, ls, lj).reshape(4, -1)[:, keep[ls]] @ (flat if every else some[ls])).reshape(4, o, m, 1)    # (u, v)
        T = G0 * x0[li][:, :, None] * f0[lj][:, None] + G1 * x1[li][:, :, None] * f1[lj][:, None]
        T -= q0[li] @ (F[lj] * K[0] + H[lj] * K[1])
        T -= q1[li] @ (F[lj] * K[2] + H[lj] * K[3])
        return (As[ls] @ T.reshape(o, -1)).reshape(n, n, n).transpose(1, 0, 2), 0.

    return raw
