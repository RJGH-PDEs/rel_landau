"""Items 6 to 11 of paper/audit.md: the assembled operators. Each check returns [(what, value, bound)].

The conservation rows vanish pointwise, and both builders of the tensor use the same radial nodes: neither sees an error of the radial rule.
radial_rule() does, with a rule that shares nothing with the code's (panels of Gauss-Legendre in sqrt(x))."""
import sys
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import kve, lpmv  # kve(n, z) = exp(z) K_n(z)

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parent)]
import juttner.layers as layers  # noqa: E402
from basis import panel_edges, panels  # noqa: E402
from juttner.axisym import AxisymOperator  # noqa: E402
from juttner.diagnostics import entropy  # noqa: E402
from juttner.evolve import evolve, perturbation  # noqa: E402
from juttner.full import FullOperator  # noqa: E402
from juttner.harmonics import allowed, harmonic_constant, harmonics, legendre, sparse_gaunt  # noqa: E402
from juttner.round import RoundOperator, orthonormal, roots_genlaguerre, values  # noqa: E402
from juttner.species import halves  # noqa: E402

rel = lambda a, b: float(abs(a - b).max() / abs(b).max())


def panel_pairs(m):
    """juttner.layers.pairs with other nodes: panels() for the outer radius; for the inner one, panels in sqrt(x) split at the kink."""
    def pairs(Xo, Xi, n_x):
        xo, ro, wo = panels(Xo.theta, m); wo = wo * np.exp(-xo) / Xo.Z
        z, w = leggauss(m); th = Xi.theta; Ro, Ri, W = [], [], []
        grid = panel_edges(th, 260.)
        for x, r, wt in zip(xo, ro, wo):
            k = np.sqrt(x * Xo.theta / th)                                         # the kink |p| = |q|
            cuts = np.sort(np.r_[grid[abs(grid - k) > .02 * k], k]) if k < grid[-1] else grid
            a, b = cuts[:-1, None], cuts[1:, None]; v = ((a + b) / 2 + (b - a) / 2 * z).ravel(); wv = ((b - a) / 2 * w).ravel()
            xi = v * v; ri = np.sqrt(th * xi * (2 + th * xi)); wi = wv * 2 * v * ri * th * (1 + th * xi) * np.exp(-xi) / Xi.Z
            Ro.append(np.full(len(ri), r)); Ri.append(ri); W.append(wt * wi)
        return np.concatenate(Ro), np.concatenate(Ri), np.concatenate(W)
    return pairs


def with_panels(call, m):
    old = layers.pairs; layers.pairs = panel_pairs(m)
    try:
        return call()
    finally:
        layers.pairs = old


def radial_rule(cases):
    """The tensor with n_x radial nodes (default 2 n + 40) against the panels, and the panels against themselves with fewer nodes."""
    out = []
    for th, n, L, n_x in cases:
        X = AxisymOperator(n, L, th, assemble=False)
        ref, less = (with_panels(lambda: layers.assemble(X, n + 36), m) for m in (20, 16)); T = layers.assemble(X, n_x)
        out += [(f'theta = {th:g}, (K+1, L) = ({n}, {L}): n_x = {n_x} against panels', rel(T, ref), 1e-12), (f'theta = {th:g}: panels, 20 against 16 nodes each', rel(less, ref), 1e-12)]
    return out


def radial_rule_cold():
    return radial_rule([(.01, 6, 4, 52), (.3, 6, 4, 52)])


def radial_rule_unit():
    return radial_rule([(1., 6, 4, 52)])


def radial_rule_hot():
    return radial_rule([(10., 6, 4, 180)])


def radial_rule_species():
    out = []
    for ta, tb in ((.3, .9), (.9, .3)):                                              # the heavier species at p, then at q
        A, B = (AxisymOperator(5, 3, t, assemble=False) for t in (ta, tb)); d = halves(A, B, n_c=161); r = with_panels(lambda: halves(A, B, n_c=161), 20)
        out.append((f'theta_a, theta_b = {ta}, {tb}: P^ab and R^ba, default n_x against panels', max(rel(x, y) for x, y in zip(d, r)), 1e-13))
        out.append((f'theta_a, theta_b = {ta}, {tb}: n_c = 121 (default) against 161', max(rel(x, y) for x, y in zip(halves(A, B), d)), 1e-13))
    return out


def default_nodes():
    """Finding F1: what the old default n_x = n + 36 lost, and the present 2 n + 40, against 3 n + 60 (theta <= 1) or 180 nodes. The bounds only record its size."""
    def error(th, n, L, n_x, more, half=False):
        X = AxisymOperator(n, L, th, assemble=False); m = n // 2 if half else n; worst = 0
        a, b = (layers.parts(X, X, k) for k in (n_x, more))
        for t in ((0, 0, 0), (2, 1, 1), (L - 1, L - 1, 2 * ((L - 1) // 2))):
            u, v = (np.subtract(*r(*t))[:m, :m, :m] for r in (a, b)); worst = max(worst, rel(u, v))
        return worst
    return [('F1: theta = 0.8, K+1 = 24: n_x = n + 36, three blocks', error(.8, 24, 8, 60, 132), 1e-4), ('F1: the same, only k < 12', error(.8, 24, 8, 60, 132, True), 1e-11),
            ('F1: the same, n_x = 2 n + 40', error(.8, 24, 8, 88, 132), 1e-10), ('F1: theta = 10, K+1 = 6: n_x = n + 36', error(10., 6, 4, 42, 180), 1e-6),
            ('F1: theta = 10, K+1 = 6: n_x = 2 n + 40 (still open for hot weights)', error(10., 6, 4, 52, 180), 1e-7)]


def node_counts():
    """The angular nodes, each direction alone, at theta near those of the runs, with enough radial nodes."""
    out = []
    for th, n, L in ((.8, 12, 5), (.3, 16, 4)):
        X = AxisymOperator(n, L, th, assemble=False); T = layers.assemble(X)
        out += [(f'theta = {th:g}: n_c = 121 (default) against 161 (tanh-sinh)', rel(T, layers.assemble(X, n_c=161)), 1e-13), (f'theta = {th:g}: 8 against 16 azimuths', rel(T, layers.assemble(X, M=16)), 1e-13)]
    return out


def angular_nodes():
    """Finding F9: the nodes in s for high degrees, on the block of the highest degrees of an operator with L of them."""
    out = []
    for L, old in ((16, 1e-10), (24, 1e-8), (32, 1e-3)):
        X = AxisymOperator(8, L, .685, assemble=False); t = (2 * ((L - 1) // 2), L - 1, L - 1); J = {c: np.subtract(*layers.parts(X, X, None, c)(*t)) for c in (81, 121, 241)}
        out += [(f'F9: L = {L}, block {t}: 81 nodes (the old default)', rel(J[81], J[241]), old), (f'F9: L = {L}: 121 nodes (default)', rel(J[121], J[241]), 1e-10)]
    return out


def entropy_code():
    """H[f | w] of a Juttner (temperature tb, four-velocity U, mass 1) against the closed form, with f projected on the basis."""
    def error(n, L, tb, U, th=.8):
        X = AxisymOperator(n, L, th, assemble=False); U0 = np.sqrt(1 + U * U); k = lambda j: kve(j, 1 / tb) / kve(2, 1 / tb); Zb = np.log(4 * np.pi * tb * kve(2, 1 / tb) * U0)
        exact = -(k(1) + 3 * tb - 1) / tb - Zb + (k(3) * U0 - tb / U0 - 1) / th + np.log(X.Z)       # rest-frame and lab energies per particle
        f = X.project(lambda r, mu: -(U0 * np.sqrt(1 + r * r) - U * r * mu - 1) / tb + (np.sqrt(1 + r * r) - 1) / th - Zb + np.log(X.Z))
        return float(abs(entropy(X.grid, perturbation(f))[0] / exact - 1))
    a, b = error(12, 7, .7, .3), error(24, 14, .7, .3)
    return [('entropy: another temperature, at rest', error(24, 2, .6, 0.), 1e-12), ('entropy: drifting, (24, 14) functions', b, 1e-6), ('and it converges: error (24, 14) / (12, 7)', b / a, .1)]


def Phi(p, q, kind='relativistic'):
    """The kernel from its definition, for vectors [..., 3] away from p = q."""
    y = p - q; I = np.eye(3); o = lambda a, b: a[..., :, None] * b[..., None, :]
    if kind == 'coulomb':
        d = np.sqrt((y * y).sum(-1))[..., None, None]; return I / d - o(y, y) / d**3
    g = np.sqrt(1 + (p * p).sum(-1)) * np.sqrt(1 + (q * q).sum(-1)); r = g - (p * q).sum(-1); w2 = (r * r - 1)[..., None, None]; r_ = r[..., None, None]
    return (r * r / g)[..., None, None] / w2**1.5 * (w2 * I - o(p, p) - o(q, q) + r_ * (o(p, q) + o(q, p)))


def vector_harmonics():
    """L[F](e) = int Phi(r_p e, r_q e') F(e') de' for F = V, W, X built on Y = P_nu(n.e), n and e in general position, by a plain product rule
    on the sphere, against the coefficients of layers.layer. No pole, no special m; any Y_nu is a combination of such functions."""
    N, rng = 8, np.random.default_rng(3); z, w = leggauss(160); ph = 2 * np.pi * np.arange(320) / 320
    z, ph = (a.ravel() for a in np.meshgrid(z, ph, indexing='ij')); wa = np.repeat(w, 320) * 2 * np.pi / 320
    E = np.stack([np.sqrt(1 - z * z) * np.cos(ph), np.sqrt(1 - z * z) * np.sin(ph), z], -1)

    def VWX(nu, n, e):
        P, D, _ = legendre(nu + 2, e @ n); P, D = P[nu][..., None], D[nu][..., None]; g = D * (n - (e @ n)[..., None] * e)
        return np.stack([g - (nu + 1) * P * e, g + nu * P * e, np.cross(e, g)])
    worst, smallest, coul = 0., np.inf, 0.
    for rp, rq in ((.6, 1.7), (2.5, .9)):
        c = np.array(layers.layer(np.array([rp]), np.array([rq]), N, 121))[..., 0]                                  # vV, vW, wV, wW, xX
        n, e = (v / np.linalg.norm(v) for v in rng.normal(size=(2, 3)))
        for kind in ('relativistic', 'coulomb'):
            K = Phi(rp * e, rq * E, kind)
            for nu in range(N):
                got = np.einsum('a,aij,faj->fi', wa, K, VWX(nu, n, E), optimize=True); V, W, X = VWX(nu, n, e[None])[:, 0]
                if kind == 'coulomb':
                    coul = max(coul, abs(got[2]).max()); continue
                want = np.array([c[0, nu] * V + c[1, nu] * W, c[2, nu] * V + c[3, nu] * W, c[4, nu] * X]); worst = max(worst, abs(got - want).max())
                if nu:
                    smallest = min(smallest, abs(c[4, nu]) / abs(c[:, nu]).max())
    return [('L[V], L[W], L[X] at a general point against the five coefficients, nu < 8', float(worst), 1e-11), ('Coulomb kernel: L[X] = 0', float(coul), 1e-11),
            ('relativistic kernel: xX is not 0 (1e-4 / smallest relative size)', float(1e-4 / smallest), 1.)]


def massless():
    """The hot limit: theta^2 Q against the massless Landau operator. For round data the angular integrals of its kernel are both 2, so, with v = |p| / theta
    and < > the mean over v^2 exp(-v) / 2,  T_isr = < P_s(v) (P_r' - P_r)(v') (P_i'(v) - P_i'(v')) >: no kink, no singularity, an exact Gauss rule."""
    n = 5; v, m = roots_genlaguerre(20, 2.); m = m / m.sum(); a, b = orthonormal(v, m, n - 1); P, D = values(a, b, v); A = (D - P) @ m
    T = np.einsum('v,sv,iv,r->isr', m, P, D, A) - np.einsum('s,v,rv,iv->isr', P @ m, m, D - P, D); ref = (T + T.transpose(0, 2, 1)) / 2
    d = [rel(t * t * RoundOperator(n, 'relativistic', t, n_x=200).Q, ref) for t in (10., 100.)]
    e = 1e3; c = np.array(layers.layer(np.array([e]), np.array([1.7 * e]), 8, 161))[..., 0]                  # vV, vW, wV, wW, xX [nu]; the limit keeps nu <= 2
    return [('round data: rows of 1 and |p| of the massless tensor', float(abs(ref[:2]).max() / abs(ref).max()), 1e-13), ('theta = 100: theta^2 Q against the massless tensor', d[1], 1e-2),
            ('10 / 100: it converges, error ratio x 10', float(10 * d[1] / d[0]), 1.), ('|p| ~ 1e3: vector-harmonic coefficients of degree nu >= 3, relative', float(abs(c[:, 3:]).max() / abs(c).max()), 1e-4)]


def rotations():
    """Q(R f) = R Q(f) for all m and a general rotation; the parity rule; the harmonics and the Gaunt table against scipy."""
    n, L = 4, 5; X = FullOperator(n, L, .7); rng = np.random.default_rng(5); R = np.linalg.qr(rng.normal(size=(3, 3)))[0]; R *= np.linalg.det(R)
    e = rng.normal(size=(400, 3)); e /= np.linalg.norm(e, axis=1)[:, None]; Y = lambda v: harmonics(L, v[:, 2], np.arctan2(v[:, 1], v[:, 0]))
    D = np.linalg.lstsq(Y(e).T, Y(e @ R).T, rcond=None)[0]                            # Yhat(R^T e) = Yhat(e) D
    f = rng.normal(size=(n, L * L)); q = X(f)
    A = AxisymOperator(3, 4, .7, builder='quadrature', workers=1).Q; odd = max(abs(A[:, i, :, s, :, r]).max() for i in range(4) for s in range(4) for r in range(4) if not allowed(i, s, r))
    z, w = leggauss(2 * L); ph = 2 * np.pi * np.arange(4 * L) / (4 * L); Z, H = (a.ravel() for a in np.meshgrid(z, ph, indexing='ij')); W = np.repeat(w, 4 * L) * 2 * np.pi / (4 * L)
    H0 = np.array([harmonic_constant(l, m) * lpmv(abs(m), l, Z) * (np.cos(m * H) if m >= 0 else np.sin(-m * H)) for l in range(L) for m in range(-l, l + 1)])
    G = np.einsum('a,ia,ja,ka->ijk', W, H0, H0, H0, optimize=True); g = 0
    for (i, s, r), M in sparse_gaunt(L).items():
        c = lambda l: slice(l * l, (l + 1)**2); g = max(g, abs(M.toarray().reshape(2 * i + 1, 2 * s + 1, 2 * r + 1) - G[c(i), c(s), c(r)]).max()); G[c(i), c(s), c(r)] = 0; G[c(i), c(r), c(s)] = 0
    return [('Q(R f) = R Q(f), random f (all l, m) and rotation R', rel(X(f @ D.T), q @ D.T), 1e-12), ('R acts as an orthogonal matrix', float(abs(D @ D.T - np.eye(L * L)).max()), 1e-12),
            ('blocks outside the selection rules, all-angles builder', float(odd / abs(A).max()), 1e-13), ('harmonics() against scipy', rel(harmonics(L, Z, H), np.sqrt(4 * np.pi) * H0), 1e-13),
            ('Gaunt table against the product rule', float(g), 1e-13), ('and nothing outside it', float(abs(G).max()), 1e-13)]


def linearised():
    """D = -2 T(., w, .): symmetric, nonnegative, with exactly the invariants in its kernel. Symmetry is not built into the quadrature, so the
    asymmetry also measures the radial error."""
    out = []
    for th in (.1, 1.):
        X = AxisymOperator(10, 6, th); D = [X.linearized(l) for l in range(6)]; top = max(abs(d).max() for d in D)
        out.append((f'theta = {th:g}: asymmetry of D, l < 6', float(max(abs(d - d.T).max() for d in D) / top), 1e-11))
        wrong = 0
        for l, d in enumerate(D):
            z = 2 if l == 0 else 1 if l == 1 else 0; lam = np.linalg.eigvalsh((d + d.T) / 2); wrong += int((abs(lam) < 1e-9 * lam[-1]).sum() != z or lam[z] <= 0)
        out.append((f'theta = {th:g}: degrees l with a wrong number of zero rates (2, 1, 0, 0, ...) or a negative one', wrong, 0))
        T = layers.assemble(X); out.append((f'theta = {th:g}: Q(w, w), before any row is set to 0', float(abs(T[:, 0, 0]).max() / abs(T).max()), 1e-13))
        out.append((f'theta = {th:g}: rows of 1, gamma, p_z as computed', float(X.residual), 1e-13))
    return out


def closed_forms():
    """<h, D h> against Metens and Balescu, Phys. Fluids B 2 (1990) 2076, eqs. (95), (98), (96): closed forms for the electron-electron operator, for
    h = p_z (gamma - K3/K2), (3 p_z^2 - p^2) / sqrt(6) and gamma^2, z = 1 / theta. Units and factors: paper/audit.md, item 6. Nothing is fitted."""
    rows = {1: [], 2: [], 0: []}; mu, wmu = leggauss(12)
    for th, n_x in ((.05, None), (.1, None), (.5, None), (1., None), (2., None), (10., 140)):
        z = 1 / th; X = AxisymOperator(4, 3, th, n_x=n_x); G = X.grid; r = X.energy.r(G.x); g = np.sqrt(1 + r * r); K = lambda n: kve(n, z); k = lambda n: kve(n, 2 * z) / K(2)**2
        x, wx = roots_genlaguerre(600, .5); m = wx * X.energy.jacobian(x); m /= m.sum(); phi = X.basis(X.radial(r), mu)[0].reshape(len(r), len(mu), 4, 3)

        def ours(l, h):
            c = np.einsum('r,a,ra,rak->k', m, wmu / 2, h, phi[..., l]); return c @ X.linearized(l) @ c
        ratio, h = K(3) / K(2), z * K(3) / K(2); q = z * z + 5 * h - h * h; cp = q / (q - 1)       # h / T; cp: their gamma, the ratio of the heat capacities
        rows[1].append(ours(1, (r * (g - ratio))[:, None] * mu) / (8 / (3 * z**6) * ((16 * z**2 + z**4 / 2) * k(0) + (24 * z + 4.5 * z**3) * k(1))) - 1)
        rows[2].append(ours(2, (r * r)[:, None] * (3 * mu * mu - 1) / 6**.5)
                       / (16 / (5 * z**6) * ((z**5 / 2 + 121 / 6 * z**3 + 40 * z) * k(1) + (4.5 * z**4 + 112 / 3 * z**2) * k(0))) - 1)
        w, xi = m / g, z * g; P = np.stack([xi**0, xi], 1); rest = xi**2 - P @ np.linalg.solve(P.T @ (w[:, None] * P), P.T @ (w * xi**2)); norm = w @ rest**2
        rows[0].append(ours(0, (g * g)[:, None] * mu**0) / (8 * norm / z**6 * ((12 + z * z / 2) * k(1) + 4 * z * k(0)) * (4 / 3 - cp) / ((5 - 3 * cp) * h - 3 * cp)) - 1)
    return [(f'l = {l}: <h, D h> against Metens-Balescu ({eq}), relative, theta = 0.05 to 10', float(abs(np.array(rows[l])).max()), b)
            for l, eq, b in ((1, 95, 1e-11), (2, 98, 1e-11), (0, 96, 1e-9))]


def stepping():
    """The order of ETDRK4 and the fixed points: a drifting Juttner, whose end state is not w."""
    X = AxisymOperator(8, 6, .8); U, tb = .3, .7; U0 = np.sqrt(1 + U * U)
    b = X.project(lambda r, mu: -(U0 * (np.sqrt(1 + r * r) - 1) - U * r * mu) / tb + (np.sqrt(1 + r * r) - 1) / .8); b /= b[0, 0]; b[2, 0] += .05; b[1, 2] += .1
    t = np.array([0, 1.]); run = lambda k, s: evolve(X, b, t, refine=k, scheme=s)[-1]
    ref = run(1.6, 'etd'); e = [abs(run(k, 'etd') - ref).max() for k in (.1, .2)]; out = [('ETDRK4: order at t = 1, |order - 4|', float(abs(np.log2(e[0] / e[1]) - 4)), .4)]
    g = evolve(X, b, np.array([0, 100., 400.]), scheme='etd')[-1]; f = g.copy(); f[0, 0] += 1; stay = [evolve(X, f, np.array([0, 20.]), refine=.1, scheme=s)[-1] for s in ('etd', 'lawson')]
    out += [('steady state: |Q(f, f)|', float(abs(X(f)).max()), 1e-12), ('ETDRK4 stays there with steps 10 times larger', float(abs(stay[0] - g).max()), 1e-11), ('Lawson does not (1e-9 / distance)', float(1e-9 / abs(stay[1] - g).max()), 1.)]
    m0, m1 = (np.array(X.moments(v)) for v in (b, f)); return out + [('mass, momentum, energy at t = 400 against t = 0', float(abs(m1 - m0).max()), 1e-12)]


CHECKS = {f.__name__: f for f in (radial_rule_cold, radial_rule_unit, radial_rule_hot, radial_rule_species, default_nodes, node_counts, angular_nodes, entropy_code, vector_harmonics, massless, rotations, linearised, closed_forms, stepping)}
