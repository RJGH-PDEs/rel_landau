"""The collision tensor assembled from the five numbers a_1 .. a_5 as the note writes it (docs/notes/juttner_note/note.tex, Step 1), against
juttner/layers.py: python3 experiments/juttner_table/assembly.py  (one process, seconds).

    Q_isj = (T_isj + T_ijs) / 2,   T_isj = Jp - Jq,   Jp, Jq = int int psi_s(p) grad phi_i(p or q) . Phi grad psi_j(q)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parents[1]), str(HERE)]
import numpy as np

from juttner import layers
from juttner.axisym import AxisymOperator
from juttner.harmonics import legendre, triples
from table import five


class Angles:
    """The three fields of the harmonics of degree nu < N and orders 0, 1 (cos), 1 (sin), and the integrals over the sphere."""

    def __init__(self, L):
        N = self.N = 2 * L + 4; M = 12
        x, w = np.polynomial.legendre.leggauss(3 * L + 6); b = 2 * np.pi * np.arange(M) / M
        z, b = np.repeat(x, M), np.tile(b, len(x)); s = np.sqrt(1 - z * z); self.w = np.repeat(w, M) * 2 * np.pi / M
        e = np.stack([s * np.cos(b), s * np.sin(b), z], -1); th = np.stack([z * np.cos(b), z * np.sin(b), -s], -1)
        ph = np.stack([-np.sin(b), np.cos(b), 0 * b], -1); P, D, DD = legendre(N, z); g = z * D - s * s * DD
        Y = np.stack([P, s * D * np.cos(b), s * D * np.sin(b)])                                          # [order, nu, point]
        G = np.stack([(-s * D)[..., None] * th, (g * np.cos(b))[..., None] * th - (D * np.sin(b))[..., None] * ph,
                      (g * np.sin(b))[..., None] * th + (D * np.cos(b))[..., None] * ph])
        self.fields = np.stack([Y[..., None] * e, G, np.cross(e, G)])                                    # [type, order, nu, point, 3]
        n = np.einsum('p,tmnpc,tmnpc->tmn', self.w, self.fields, self.fields); self.norm = np.where(n > 1e-12, n, np.inf)
        c = np.sqrt(2 * np.arange(L) + 1); self.Y = c[:, None] * P[:L]; self.G = c[:, None, None] * G[0, :L]; self.e = e
        self.right = np.einsum('p,lp,tmnpa->ltmna', self.w, self.Y, self.fields)                         # int Y_s e_a . field

    def two(self, l):
        return np.stack([self.Y[l][:, None] * self.e, self.G[l]])                                        # the radial and the gradient field of Y_l

    def gaunt(self, li, ls, lj):
        return np.sum(self.w * self.Y[li] * self.Y[ls] * self.Y[lj]), np.einsum('p,p,pc,pc', self.w, self.Y[ls], self.G[li], self.G[lj])

    def product(self, li, ls, lj):
        """[u, v, n, nu]: the factor of a_n(nu) in sum_a int Y_s e_a . L[(d_a phi_i) grad psi_j], u, v = parts of the two gradients."""
        c = np.einsum('p,upa,vpc,tmnpc->uvatmn', self.w, self.two(li), self.two(lj), self.fields, optimize=True) / self.norm
        r = self.right[ls]
        go = lambda i, o: np.einsum('uvamn,mna->uvn', c[:, :, :, i], r[o])                              # field i in, field o out
        return np.stack([go(0, 0), go(1, 0), go(0, 1), go(1, 1), go(2, 2)], 2)


def compare(n, L, theta):
    X = AxisymOperator(n, L, theta); raw = layers.parts(X, X); S = Angles(L)
    rp, rq, W = layers.pairs(X, X, 2 * n + 40)
    a = np.array(five(rp, rq, S.N))                                                                      # a_1 .. a_5 [n, nu, pair]
    A, B, C, _ = X.radial(rp); Aq, Bq, Cq, xr = X.radial(rq); l = np.arange(L)[:, None, None]
    test_p, test_q, trial = (B + l * C, C), (Bq + l * Cq, Cq), (Bq + l * Cq - Aq * xr, Cq)              # radial, gradient parts [l, k, pair]
    T, err, big, g1, far = np.zeros((n, L) * 3), np.zeros(2), np.zeros(2), 0., 0.
    for li, ls, lj in triples(L):
        G0, G1 = S.gaunt(li, ls, lj); F, H = trial[0][lj], trial[1][lj]; Rs = A[ls] * W; a1, a2, a3, a4, _ = a[:, lj]
        g1 = max(g1, abs(G1 - (li * (li + 1) + lj * (lj + 1) - ls * (ls + 1)) / 2 * G0))
        J = np.einsum('it,jt,st->isj', test_p[0][li], (a1 * F + a2 * H) * G0, Rs, optimize=True) \
            + np.einsum('it,jt,st->isj', test_p[1][li], (a3 * F + a4 * H) * G1, Rs, optimize=True)
        c = S.product(li, ls, lj); nu = np.arange(S.N)
        keep = np.zeros((5, S.N), bool); keep[:4] = abs(nu - ls) == 1; keep[4] = nu == ls                # the degrees that the note keeps
        far = max(far, abs(c * ~keep).max() / max(abs(c).max(), 1e-300)); c = c * keep
        K = np.einsum('uvnm,nmt->uvt', c, a, optimize=True)
        Jq = sum(np.einsum('it,jt,st->isj', test_q[u][li], trial[v][lj] * K[u, v], Rs, optimize=True) for u in (0, 1) for v in (0, 1))
        for i, (mine, code) in enumerate(zip((J, Jq), raw(li, ls, lj))):
            err[i] = max(err[i], abs(mine - code).max()); big[i] = max(big[i], abs(code).max())
        T[:, li, :, ls, :, lj] = J - Jq
    Q = (T + T.transpose(0, 1, 4, 5, 2, 3)) / 2
    return X, Q, err / big, g1, far


if __name__ == '__main__':
    for n, L, theta in ((4, 4, 1.), (6, 6, .1), (6, 6, 1.), (6, 6, 10.)):
        X, Q, (ep, eq), g1, far = compare(n, L, theta)
        print(f'n {n}, L {L}, theta {theta:4g}: Jp {ep:.1e}, Jq {eq:.1e}, Q {abs(Q - X.Q).max() / abs(X.Q).max():.1e};  '
              f'G1 identity {g1:.1e}, other degrees in Jq {far:.1e}', flush=True)
        if n == 4:
            R = AxisymOperator(n, L, theta, builder='quadrature', workers=1).Q
            print(f'    Q against the quadrature in all the angles: {abs(Q - R).max() / abs(R).max():.1e}')
