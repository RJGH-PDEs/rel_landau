"""Items 1, 3, 4, 5, 10 of paper/audit.md: the kernel as coded, the radial basis and the ETD coefficients against mpmath, and the basis against
quadratures it does not use. Each check returns [(what, value, bound)]."""
import sys
import warnings
from pathlib import Path

import mpmath as mp
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import eval_genlaguerre, gammaln, kve

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from juttner.axisym import AxisymOperator, legendre  # noqa: E402
from juttner.evolve import etd_coefficients  # noqa: E402
from juttner.round import Energy, kernel, roots_genlaguerre  # noqa: E402

err = lambda a, b: float(abs(mp.mpf(float(a)) - b) / abs(b))


def panel_edges(theta, top):
    """In v = sqrt(x), from 0 to sqrt(top): doubling from the distance sqrt(2 / theta) of the branch point of r(v), at most 2 wide."""
    e = [0.]; c = min(1., np.sqrt(2 / theta)) / 2
    while e[-1] < np.sqrt(top):
        e.append(e[-1] + min(2., max(c, e[-1])))
    e[-1] = np.sqrt(top); return np.array(e)


def panels(theta, m=24, top=260.):
    """An independent rule for int ... r^2 dr: Gauss-Legendre on panels in v = sqrt(x) (r is smooth in v). top: where exp(-x) times the
    polynomials is negligible; P_k^2 exp(-x) reaches x ~ 4 k."""
    cuts = panel_edges(theta, top)
    z, w = leggauss(m); a, b = cuts[:-1, None], cuts[1:, None]; v = ((a + b) / 2 + (b - a) / 2 * z).ravel(); wv = ((b - a) / 2 * w).ravel()
    x = v * v; r = np.sqrt(theta * x * (2 + theta * x)); return x, r, wv * 2 * v * r * theta * (1 + theta * x)      # r^2 dr = r gamma dgamma


def kernel_code():
    """round.kernel against the definition at 60 digits, also very close to the diagonal; and the limit of small momenta."""
    mp.mp.dps = 60; worst = {'relativistic': 0., 'coulomb': 0.}
    for rp in (1e-3, .7, 30.):
        for d in (.5, 1e-3, 1e-8):
            rq = rp * (1 + d)
            for s in (1.3, 1e-2, 1e-9, 1e-16):
                P, Q, S = mp.mpf(rp), mp.mpf(rq), mp.mpf(s); c = 1 - S; sn = mp.sqrt(S * (2 - S))
                ep, eq = mp.matrix([0, 0, 1]), mp.matrix([sn, 0, c]); p, q = P * ep, Q * eq; y = p - q
                dot = lambda a, b: mp.fsum(a[i] * b[i] for i in range(3))
                r = mp.sqrt(1 + P * P) * mp.sqrt(1 + Q * Q) - dot(p, q); lam = r * r / mp.sqrt((1 + P * P) * (1 + Q * Q)) / (r * r - 1)**mp.mpf(1.5)
                y2 = dot(y, y)
                form = {'relativistic': lambda a, b: lam * ((r * r - 1) * dot(a, b) - dot(a, y) * dot(b, y) + (r - 1) * (dot(a, p) * dot(b, q) + dot(a, q) * dot(b, p))),
                        'coulomb': lambda a, b: (dot(a, b) - dot(a, y) * dot(b, y) / y2) / mp.sqrt(y2)}
                for k in worst:
                    a, b = kernel(k, np.float64(rp), np.float64(rq), np.float64(s)); size = 1 / mp.sqrt(y2) if k == 'coulomb' else lam * (r * r - 1) * (1 + P * P)
                    worst[k] = max(worst[k], *(float(abs(mp.mpf(float(v)) - form[k](eq, e)) / size) for v, e in ((a, ep), (b, eq))))
    e = [abs(np.array(kernel('relativistic', t * .7, t * 1.1, .4)) * t / np.array(kernel('coulomb', .7, 1.1, .4)) - 1).max() for t in (1e-2, 1e-3)]
    return [('relativistic kernel against 60 digits, |p-q|/|p| down to 1e-8 (relative to gamma^2 Lambda rho tau)', worst['relativistic'], 1e-14),
            ('Coulomb kernel, the same', worst['coulomb'], 1e-14), ('small momenta: relative distance to Coulomb at |p| ~ 1e-3', float(e[1]), 1e-5),
            ('and it is quadratic in |p|: |ratio / 100 - 1|', float(abs(e[0] / e[1] / 100 - 1)), 1e-2)]


def reference(theta, l, K, dps=110):
    """a_k, b_k of the orthonormal polynomials of d mu_l, degrees <= K, from the moments at dps digits (Cholesky of the Hankel matrix):
    no Gauss rule and no Lanczos. Moments by the trapezoid rule in t, x = exp(t - exp(-t)) (double exponential)."""
    mp.mp.dps = dps; th = mp.mpf(theta); N = 2 * K + 2; h = mp.mpf(1) / 40; mom = [mp.mpf(0)] * (N + 1)
    for j in range(-6 * 40, 8 * 40):
        t = j * h; x = mp.exp(t - mp.exp(-t))
        if x > 700 + 12 * l:
            break
        v = mp.exp(-x) * (x * (2 + th * x))**(l + mp.mpf(1) / 2) * (1 + th * x) * x * (1 + mp.exp(-t))
        for i in range(N + 1):
            mom[i] += v; v *= x
    R = mp.cholesky(mp.matrix(K + 2, K + 2) + mp.matrix([[mom[i + j] / mom[0] for j in range(K + 2)] for i in range(K + 2)]))   # lower
    r = lambda i, j: R[j, i] if j >= i else mp.mpf(0)
    a = [r(k, k + 1) / r(k, k) - (r(k - 1, k) / r(k - 1, k - 1) if k else 0) for k in range(K + 1)]
    return a, [r(k, k) / r(k - 1, k - 1) for k in range(1, K + 1)]


def recurrence(cases):
    out = []
    for th, l, K in cases:
        a, b = reference(th, l, K); X = AxisymOperator(K + 1, l + 1, th, assemble=False); A, B = X.rec[l]
        out.append((f'theta = {th:g}, l = {l}, degree <= {K}: a_k, b_k against 110 digits', max([err(A[k], a[k]) for k in range(K + 1)] + [err(B[k + 1], b[k]) for k in range(K)]), 1e-12))
    return out


def recurrence_cold():
    return recurrence([(.01, 0, 31), (.1, 3, 31), (.1, 31, 31)])


def recurrence_unit():
    return recurrence([(1., 0, 31), (1., 7, 31), (1., 31, 31), (1., 45, 12)])


def recurrence_hot():
    return recurrence([(3., 0, 31), (10., 0, 31), (10., 20, 31)])


def basis_properties():
    """Orthonormality and the invariants with panels(), which the code does not use; Z against the Bessel function; the Laguerre limits."""
    n, L, out = 12, 9, []
    for th in (.05, 1., 5.):
        X = AxisymOperator(n, L, th, assemble=False); x, r, wr = panels(th); mu, wm = leggauss(24)
        phi = X.basis(X.radial(r), mu)[0]; m = (wr * np.exp(-x) / X.Z)[:, None] * wm * 2 * np.pi
        M = np.einsum('ra,rai,raj->ij', m, phi, phi, optimize=True)
        out.append((f'theta = {th:g}: mass matrix - 1, (K+1, L) = ({n}, {L})', float(abs(M - np.eye(n * L)).max()), 1e-12))
        out.append((f'theta = {th:g}: Z against 4 pi theta K_2(1/theta) e^(1/theta)', abs(X.Z / (4 * np.pi * th * kve(2, 1 / th)) - 1), 1e-13))
        c = np.random.default_rng(0).normal(size=(n, L)); f = (phi @ c.ravel()) * m; g = np.sqrt(1 + r * r)[:, None]
        direct = np.array([f.sum(), (f * r[:, None] * mu).sum(), (f * g).sum()])
        out.append((f'theta = {th:g}: moments() of random coefficients against integrals', float(abs(np.array(X.moments(c)) - direct).max() / abs(direct).max()), 1e-12))
    k = np.arange(8)
    for name, th, alpha in (('theta -> 0: Laguerre, alpha = l + 1/2', (1e-4, 1e-5), lambda l: l + .5), ('theta -> oo: Laguerre, alpha = 2 l + 2', (1e2, 1e3), lambda l: 2 * l + 2)):
        d = []
        for t in th:
            X = AxisymOperator(8, 4, t, assemble=False)
            d.append(max(max(abs(X.rec[l][0] / (2 * k + alpha(l) + 1) - 1).max(), abs(X.rec[l][1][1:8] / np.sqrt(k[1:] * (k[1:] + alpha(l))) - 1).max()) for l in range(1, 4)))
        out += [(name + f', theta = {th[1]:g}: a_k, b_k', float(d[1]), 1e-2), (name + ': first order, |ratio / 10 - 1|', float(abs(d[0] / d[1] / 10 - 1)), .15)]
    return out


def basis_limits():
    """The remark "one basis, two limits" of the note: weight and test functions, with constants and signs, at fixed v (p = sqrt(theta) v or theta v)."""
    v = np.linspace(.1, 6, 30); k = np.arange(6)[:, None]; out = []
    for name, thetas, unit, order in (('cold', (1e-4, 1e-5), np.sqrt, 1), ('hot', (1e2, 1e3), lambda t: t, 2)):   # hot: x = gamma / theta - 1 / theta, a shift that drops out
        d = []
        for t in thetas:
            X = AxisymOperator(6, 4, t, assemble=False); r = unit(t) * v; A = X.radial(r)[0]; w = np.exp(-(np.sqrt(1 + r * r) - 1) / t) / X.Z * unit(t)**3; e = []
            e.append(abs(w / (np.exp(-v * v / 2) / (2 * np.pi)**1.5 if name == 'cold' else np.exp(-v) / (8 * np.pi)) - 1).max())
            for l in range(4):
                if name == 'cold':
                    c = np.exp((1.5 * np.log(2 * np.pi) + gammaln(k + 1) - (l + .5) * np.log(2) - gammaln(k + l + 1.5)) / 2); P = eval_genlaguerre(k, l + .5, v * v / 2)
                else:
                    c = np.exp((np.log(8 * np.pi) + gammaln(k + 1) - gammaln(k + 2 * l + 3)) / 2); P = eval_genlaguerre(k, 2 * l + 2, v)
                want = (-1.)**k * c * P * v**l / np.sqrt(4 * np.pi)                  # the code's harmonics are sqrt(4 pi) times orthonormal ones
                e.append((abs(A[l] - want).max(-1) / abs(want).max(-1)).max())
            d.append(max(e))
        out += [(f'{name}: weight and functions, k < 6, l < 4, theta = {thetas[1]:g}', float(d[1]), 1e-2), (f'{name}: order in theta, |order - {order}|', float(abs(np.log10(d[0] / d[1]) - order)), .15)]
    return out


def overflow():
    """r^(2l) overflows in AxisymOperator.__init__ from the degree l with (r at the last of the 600 nodes)^(2l) > 1.8e308: it depends on theta."""
    warnings.simplefilter('ignore'); out = []; xm = roots_genlaguerre(600, .5)[0][-1]
    for th in (.1, 1., 10.):
        r = Energy('relativistic', th).r(xm); L = int(np.floor(np.log(np.finfo(float).max) / (2 * np.log(r)))) + 1       # the largest L that works

        def fine(L):
            try:
                X = AxisymOperator(3, L, th, assemble=False)
                return bool(np.isfinite(X.scale).all() and all(np.isfinite(v).all() for ab in X.rec for v in ab))
            except Exception:
                return False
        out.append((f'theta = {th:g}: largest L is {L}, as predicted (0 = yes)', int(not (fine(L) and not fine(L + 1))), 0))
    return out


def representability():
    """f = Juttner(theta_b, U) is in the space (f^2 / w integrable) iff theta > (U0 + U) theta_b / 2."""
    worst = 0
    for th, tb, U in ((.6, .2, 1.), (.6, .2, 4.), (1., .5, .3)):
        U0 = np.sqrt(1 + U * U); r = 1e9; slope = (-2 * (U0 * np.sqrt(1 + r * r) - U * r) / tb + np.sqrt(1 + r * r) / th) / r          # of log(f^2 / w), along U
        worst = max(worst, abs(slope - (1 / th - 2 * (U0 - U) / tb)), float((slope < 0) != (th > (U0 + U) * tb / 2)))
    norms = []
    for ratio in (1.8, 2.2):                                                       # U = 0: critical at theta_b = 2 theta
        X = AxisymOperator(48, 1, 1., assemble=False); x, wx = roots_genlaguerre(600, .5); r = X.energy.r(x)
        m = wx * X.energy.jacobian(x) * 4 * np.pi / X.Z; x, r, m = (v[m > 0] for v in (x, r, m))   # f_k = int w exp((1 - 1/ratio) x) P_k: log-safe product
        f = (np.exp(np.log(m) + (1 - 1 / ratio) * x) * X.radial(r)[0][0]).sum(-1); S = np.cumsum(f * f); norms.append(S[-1] / S[23])
    return [('slope of log(f^2 / w) and its sign against the criterion', float(worst), 1e-8),
            ('theta_b = 1.8 theta: |f_h|^2 with 48 against 24 functions, ratio - 1', float(norms[0] - 1), .02),
            ('theta_b = 2.2 theta: it diverges, 1 / ratio', float(1 / norms[1]), 1e-2)]


def etd_code():
    mp.mp.dps = 60; worst = 0.
    for c in (0., -1e-12, -1e-4, -.3, -1., -1.0001, -20., -1e3, -1e6):
        z = mp.mpf(c); E = mp.exp(z)
        ref = (mp.mpf(1) / 2, mp.mpf(1) / 6, mp.mpf(1) / 6, mp.mpf(1) / 6) if c == 0 else \
            ((mp.exp(z / 2) - 1) / z, (-4 - z + E * (4 - 3 * z + z * z)) / z**3, (2 + z + E * (z - 2)) / z**3, (-4 - 3 * z - z * z + E * (4 - z)) / z**3)
        worst = max(worst, *(err(v[0], w) for v, w in zip(etd_coefficients(np.array([c])), ref)))
    return [('ETDRK4 coefficients against 60 digits, -1e6 <= lambda h <= 0', worst, 1e-12)]


CHECKS = {f.__name__: f for f in (kernel_code, recurrence_cold, recurrence_unit, recurrence_hot, basis_properties, basis_limits, overflow, representability, etd_code)}
