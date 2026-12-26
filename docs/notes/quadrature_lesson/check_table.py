"""Checks the table of the lesson note (Theorem "The five numbers", lesson.tex): the kernel on the fields red, blue and green.

1. Against a direct integral over the whole sphere, for a made-up kernel with the two symmetries (not a symmetric matrix), random
   harmonics of degree l (all orders m) and random points e. It uses nothing from juttner/.
2. Against the closed Coulomb formulas in V, W, X of the Coulomb paper (its appendix, eqs. SV, SW, SX, built from Corona and Veerapaneni 2018).
3. Against the Laplace kernel I/|u| (one number each for V, W, X: the scalar numbers of degrees l + 1, l - 1, l) and, on the sphere, the
   eigenvalues of the Stokes single layer in Theorem 2 of Corona and Veerapaneni.
4. Against juttner/layers.py for the relativistic kernel, after changing from (V, W) to (red, blue).

Run from any folder: python3 docs/notes/quadrature_lesson/check_table.py"""
import sys
from pathlib import Path
import numpy as np
from numpy.polynomial import legendre as leg

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from juttner.layers import layer
from juttner.round import kernel_scalars, tanh_sinh

dot = lambda u, v: (u * v).sum(-1)


def P(l, c):
    """P_l and its first two derivatives."""
    a = np.eye(l + 1)[l]
    return leg.legval(c, a), leg.legval(c, leg.legder(a)), leg.legval(c, leg.legder(a, 2))


def table(phi, l, c, s, w):
    """The table of the note: M [out, in] in the order red, blue, green. phi(u, e, e', v) = u . Phi(e, e') v; c, s = cos, sin; w: weights dc."""
    e, n, h = np.eye(3)[[2, 0, 1]]                                   # h = e x n
    ep = c[:, None] * e + s[:, None] * n; t = c[:, None] * n - s[:, None] * e
    k1, k2, k3, k4, k5 = (phi(u, e, ep, v) for u, v in ((e, ep), (e, t), (n, ep), (n, t), (h, h)))
    p, d, dd = P(l, c); g = c * d - s * s * dd; N = l * (l + 1); I = lambda f: 2 * np.pi * np.sum(w * f)
    return np.array([[I(k1 * p), -I(k2 * s * d), 0], [I(k3 * s * d) / N, I(k4 * g + k5 * d) / N, 0], [0, 0, I(k5 * g + k4 * d) / N]])


def made_up(u, e, ep, v):
    """Phi = a0 I + a1 e e^T + a2 e' e'^T + a3 e e'^T + a4 e' e^T, the general form with the two symmetries; a_i functions of c.
    The factor 1 / (1.2 - c) peaks at e' = e, as the real kernels do; without it the numbers of high degree are tiny and rounding dominates them."""
    c = dot(e, ep); ue, up, ve, vp = dot(u, e), dot(u, ep), dot(v, e), dot(v, ep)
    return (np.exp(c) * dot(u, v) + np.cos(2 * c) * ue * ve + c**3 * up * vp + np.sin(1 + c) * ue * vp + np.exp(-c * c) * up * ve) / (1.2 - c)


def relativistic(rp, rq):
    def phi(u, e, ep, v):
        p, q = rp * e, rq * ep; y = p - q; rho, rho_tau, lam = kernel_scalars(rp, rq, 1 - dot(e, ep))
        return lam * (rho_tau * dot(u, v) - dot(u, y) * dot(y, v) + rho * (dot(u, p) * dot(q, v) + dot(u, q) * dot(p, v)))
    return phi


def direct(rng):
    """Largest error of the table against the integral over the sphere, axes fixed in the laboratory (not at e)."""
    z, wz = leg.leggauss(60); ph = 2 * np.pi * np.arange(120) / 120
    Z, F = (a.ravel() for a in np.meshgrid(z, ph, indexing='ij')); S = np.sqrt(1 - Z * Z)
    ep, W = np.stack([S * np.cos(F), S * np.sin(F), Z], -1), np.repeat(wz, 120) * 2 * np.pi / 120
    c, w = leg.leggauss(60); s = np.sqrt(1 - c * c); worst = 0
    for l in range(1, 8):
        for _ in range(3):
            ax = rng.normal(size=(2 * l + 1, 3)); ax /= np.linalg.norm(ax, axis=1)[:, None]; co = rng.normal(size=2 * l + 1)

            def fields(x):                                         # Y(x) = sum_j co_j P_l(x . a_j), a general harmonic of degree l
                x = np.atleast_2d(x); xa = x @ ax.T; p, d, _ = P(l, xa)
                Y = p @ co; G = (d * co) @ ax - ((d * co * xa).sum(1))[:, None] * x
                return np.stack([Y[:, None] * x, G, np.cross(x, G)])
            e = rng.normal(size=3); e /= np.linalg.norm(e)
            Fin, Fout, M = fields(ep), fields(e)[:, 0], table(made_up, l, c, s, w)
            out = np.array([[np.sum(W * made_up(u, e, ep, b)) for u in np.eye(3)] for b in Fin])      # [in, component]
            worst = max(worst, abs(out - M.T @ Fout).max() / abs(out).max())
    return worst


def from_vw(l, vV, vW, wV, wW, xX):
    """The matrix in (red, blue, green) from the coefficients in (V, W, X); vW is the part of L[V] on W."""
    B = np.array([[-(l + 1), l], [1, 1]]); R = np.zeros((3, 3))                                       # V, W in terms of red, blue
    R[:2, :2] = B @ [[vV, wV], [vW, wW]] @ np.linalg.inv(B); R[2, 2] = xX
    return R


def coulomb():
    """Largest relative error of the table against the closed formulas, for I/|u| - u u^T/|u|^3, u = p - q."""
    c, w = leg.leggauss(200); s = np.sqrt(1 - c * c); worst = 0
    for rp, rq in ((.5, 1.), (1., .6), (1.3, 1.), (.7, 1.)):
        def phi(u, e, ep, v):
            y = rp * e - rq * ep; d = np.sqrt(dot(y, y)); return dot(u, v) / d - dot(u, y) * dot(y, v) / d**3
        r = rp / rq
        for l in range(1, 8):
            v0, w0, h = (l + 1) / ((2 * l + 1) * (2 * l + 3)), l / ((2 * l + 1) * (2 * l - 1)), 1 / (2 * (2 * l + 1))
            co = ((v0 * r**(l + 1), (l + 1) * h * (r**(l - 1) - r**(l + 1)), 0, w0 * r**(l - 1), 0) if r <= 1 else
                  (v0 * r**(-l - 2), 0, l * h * (r**-l - r**(-l - 2)), w0 * r**-l, 0))
            R = 8 * np.pi / rq * from_vw(l, *co)
            worst = max(worst, abs(table(phi, l, c, s, w) - R).max() / abs(R).max())
    return worst


def laplace_stokes():
    """Largest relative errors of the table for the Laplace kernel (several radii) and for the Stokes single layer (r_p = r_q = 1,
    singular at s_ = 0 like s_^(-1/2), so the rule is cut closer to 0 than the default: with T = 3.2 the error is 4e-8)."""
    c, w = leg.leggauss(200); s = np.sqrt(1 - c * c); lap = sto = 0
    s_, ws = tanh_sinh(241, T=3.6); cs, ss = 1 - s_, np.sqrt(s_ * (2 - s_))

    def stokes(u, e, ep, v):
        y = e - ep; d = np.sqrt(2 * s_); return (dot(u, v) / d + dot(u, y) * dot(y, v) / d**3) / (8 * np.pi)
    for l in range(1, 8):
        for rp, rq in ((.5, 1.), (1., .6), (1.3, 1.), (.7, 1.)):
            lam = lambda k: 4 * np.pi / (2 * k + 1) * min(rp, rq)**k / max(rp, rq)**(k + 1)
            M = table(lambda u, e, ep, v: dot(u, v) / np.sqrt(rp**2 + rq**2 - 2 * rp * rq * dot(e, ep)), l, c, s, w)
            R = from_vw(l, lam(l + 1), 0, 0, lam(l - 1), lam(l)); lap = max(lap, abs(M - R).max() / abs(R).max())
        R = from_vw(l, l / ((2 * l + 1) * (2 * l + 3)), 0, 0, (l + 1) / ((2 * l + 1) * (2 * l - 1)), 1 / (2 * l + 1))
        sto = max(sto, abs(table(stokes, l, cs, ss, ws) - R).max() / abs(R).max())
    return lap, sto


def solver():
    """Largest relative error of the table against juttner/layers.py."""
    s_, w = tanh_sinh(241); worst = 0
    for rp, rq in ((.5, 1.), (2., .7), (1., 1.3), (.01, .02)):
        co = [v[:, 0] for v in layer(np.array([rp]), np.array([rq]), 8, n_c=241)]
        for l in range(1, 8):
            M = table(relativistic(rp, rq), l, 1 - s_, np.sqrt(s_ * (2 - s_)), w)
            R = from_vw(l, *(v[l] for v in co))
            worst = max(worst, abs(M - R).max() / abs(R).max())
    return worst


if __name__ == '__main__':
    print('made-up kernel, integral over the sphere: %.1e' % direct(np.random.default_rng(0)))
    print('Coulomb kernel, closed formulas:          %.1e' % coulomb())
    print('Laplace kernel, Stokes on the sphere:     %.1e, %.1e' % laplace_stokes())
    print('relativistic kernel, juttner/layers.py:   %.1e' % solver())
