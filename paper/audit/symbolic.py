"""Items 1, 2, 3, 10, 11 of paper/audit.md: identities, by sympy. Each check returns [(what, value, bound)]; for an identity the value is
the number of entries that do not simplify to 0, and the bound is 0."""
import sympy as sp

p, q = sp.Matrix(sp.symbols('p1:4', real=True)), sp.Matrix(sp.symbols('q1:4', real=True))
gp, gq = sp.symbols('g_p g_q', positive=True)                                    # gamma_p, gamma_q, with gamma^2 = 1 + |p|^2 imposed by zero()
rho = gp * gq - p.dot(q) - 1; tau = rho + 2; y = p - q
S = rho * tau * sp.eye(3) - y * y.T + rho * (p * q.T + q * p.T)                  # the note's S


def zero(e):
    """Is the polynomial e zero when gamma_p^2 = 1 + |p|^2, gamma_q^2 = 1 + |q|^2?"""
    return sp.reduced(sp.expand(e), [gp**2 - 1 - p.dot(p), gq**2 - 1 - q.dot(q)], gp, gq, *p, *q)[1] == 0


def failures(entries):
    return sum(not zero(e) for e in entries)


def kernel_identities():
    r = gp * gq - p.dot(q); BB = (r**2 - 1) * sp.eye(3) - p * p.T - q * q.T + r * (p * q.T + q * p.T)
    n, u, v = p.cross(q), gq * p - gp * q, None                                  # u = gamma_p gamma_q (p / gamma_p - q / gamma_q)
    v = u.cross(n)                                                               # the third axis
    swap = dict(zip([*p, *q, gp, gq], [*q, *p, gq, gp]))
    return [('S is the Beliaev-Budker matrix (r^2-1) I - pp - qq + r (pq + qp), r = rho + 1', failures(S - BB), 0),
            ('rho tau = r^2 - 1', failures([rho * tau - (r**2 - 1)]), 0),
            ('rho (g_p g_q + 1 + p.q) = |p-q|^2 + |p x q|^2 (the form used in the code)', failures([rho * (gp * gq + 1 + p.dot(q)) - y.dot(y) - n.dot(n)]), 0),
            ('S symmetric as a matrix and in (p, q)', failures([*(S - S.T), *(S - S.subs(swap, simultaneous=True))]), 0),
            ('S (p/g_p - q/g_q) = 0', failures(S * u), 0),
            ('S n = rho tau n, n = p x q', failures(S * n - rho * tau * n), 0),
            ('S v = |g_q p - g_p q|^2 v, v = u x n: the third eigenvalue', failures(S * v - u.dot(u) * v), 0),
            ('rho tau = |g_q p - g_p q|^2 - |p x q|^2 (Strain-Taskovic eq. 27)', failures([rho * tau - u.dot(u) + n.dot(n)]), 0)]


def massless_kernel():
    """|p|, |q| -> oo at fixed directions e, f: Phi -> M = (1 - e.f) I + e f^T + f e^T."""
    e, f = p, q; unit = lambda v: sp.reduced(sp.expand(v), [e.dot(e) - 1, f.dot(f) - 1], *p, *q)[1]; c = e.dot(f)
    M = (1 - c) * sp.eye(3) + e * f.T + f * e.T; n, d, s = e.cross(f), e - f, e + f; bad = lambda v: sum(unit(x) != 0 for x in v)
    t = sp.Symbol('t', positive=True); E, F = sp.Matrix([sp.Rational(3, 5), 0, sp.Rational(4, 5)]), sp.Matrix([0, sp.Rational(5, 13), sp.Rational(12, 13)])
    P, Q = 2 * t * E, 3 * t * F; g, h = sp.sqrt(1 + 4 * t * t), sp.sqrt(1 + 9 * t * t); r = g * h - P.dot(Q); y = P - Q
    Phi = r**2 / (g * h) / (r**2 - 1)**sp.Rational(3, 2) * ((r**2 - 1) * sp.eye(3) - y * y.T + (r - 1) * (P * Q.T + Q * P.T)); at = dict(zip([*p, *q], [*E, *F]))
    return [('the limit, at one pair of directions (exact)', sum(sp.simplify(sp.limit(a, t, sp.oo) - b) != 0 for a, b in zip(Phi, M.subs(at))), 0),
            ('M (e - f) = 0', bad(M * d), 0), ('M (e x f) = (1 - c) e x f', bad(M * n - (1 - c) * n), 0), ('M (e + f) = 2 (e + f): the third eigenvalue', bad(M * s - 2 * s), 0)]


def weak_form():
    """The integrand at (p, q), with a = f(p), A = grad f(p), b = f(q), B = grad f(q), P = grad phi(p), Q = grad phi(q). Integrals over (p, q)
    are equal if the integrands agree after averaging with the swap p <-> q."""
    M = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f'M{min(i, j)}{max(i, j)}'))      # Phi: any symmetric matrix, unchanged by the swap
    vec = lambda s: sp.Matrix(sp.symbols(f'{s}1:4'))
    A, B, P, Q = map(vec, 'ABPQ'); a, b = sp.symbols('a b')
    As, Bs, Ar, Br = map(vec, ('As', 'Bs', 'Ar', 'Br')); a_s, bs, ar, br = sp.symbols('as bs ar br')
    pairs = [*zip(A, B), *zip(P, Q), (a, b), *zip(As, Bs), *zip(Ar, Br), (a_s, bs), (ar, br)]
    swap = {k: v for x, z in pairs for k, v in ((x, z), (z, x))}
    same = lambda e, g: int(sp.expand(e + e.subs(swap, simultaneous=True) - g - g.subs(swap, simultaneous=True)) != 0)
    dot = lambda x, z: (x.T * M * z)[0]
    parts = -dot(P, b * A - a * B)                                                # after integrating by parts once
    note = -sp.Rational(1, 2) * dot(P - Q, b * A - a * B)                         # note, eq. (weak)
    code = a * dot(B, P - Q)                                                      # code: psi_s(p) grad psi_r(q) . Phi (grad phi(p) - grad phi(q))
    Qisr = -sp.Rational(1, 2) * dot(P - Q, br * As - a_s * Br)                    # note, Q_isr
    T = lambda a1, B2: a1 * dot(B2, P - Q)
    return [('by parts = the symmetrised form of the note', same(parts, note), 0), ('by parts = the form of the code', same(parts, code), 0),
            ('Q_isr (note) = (T_isr + T_irs) / 2 (code)', same(Qisr, (T(a_s, Br) + T(ar, Bs)) / 2), 0),
            ('the opposite sign is rejected', 1 - same(parts, -code), 0)]


def measure():
    x, t, r, l = sp.symbols('x theta r l', positive=True); g = 1 + t * x; R = sp.sqrt(t * x * (2 + t * x))
    dr = sp.diff(R, x); jac = R**2 * dr / sp.sqrt(x)                              # Energy.jacobian: r^2 dr/dx / sqrt(x)
    mu = t**(l + sp.Rational(3, 2)) * (x * (2 + t * x))**(l + sp.Rational(1, 2)) * g      # the note's d mu_l, without exp(-x) / Z
    bad = sum(sp.simplify((R**(2 * n + 2) * dr / mu.subs(l, n))**2 - 1) != 0 for n in range(6))
    low, high = [], []
    for n in range(6):                                                            # the two limits: mu_l / (power of theta) -> power of x
        m = mu.subs(l, n)
        low.append(sp.simplify(sp.limit(m / t**(n + sp.Rational(3, 2)), t, 0) / x**(n + sp.Rational(1, 2)) - 2**(n + sp.Rational(1, 2))) != 0)
        high.append(sp.simplify((sp.limit(sp.powsimp(m**2 / t**(4 * n + 6)), t, sp.oo)) - x**(4 * n + 4)) != 0)
    return [('gamma(r(x)) = 1 + theta x', int(sp.simplify(1 + R**2 - g**2) != 0), 0), ('r^(2l+2) dr = d mu_l, l < 6', bad, 0),
            ('jacobian -> theta sqrt(2 theta) as x -> 0', int(sp.simplify(sp.limit(jac, x, 0) - t * sp.sqrt(2 * t)) != 0), 0),
            ('theta -> 0: d mu_l ~ x^(l+1/2), l < 6', sum(low), 0), ('theta -> oo: d mu_l ~ x^(2l+2), l < 6', sum(high), 0)]


def etd_fixed_points():
    """ETDRK4 (evolve.py) for y' = lam y + N, h = 1, c = lam: if N(y*) = -lam y* and every stage sits at y*, the step returns y*."""
    c, ys = sp.symbols('c y'); E = sp.exp(c / 2); q_ = (E - 1) / c; N = -c * ys
    f1 = (-4 - c + E**2 * (4 - 3 * c + c * c)) / c**3; f2 = (2 + c + E**2 * (c - 2)) / c**3; f3 = (-4 - 3 * c - c * c + E**2 * (4 - c)) / c**3
    stage = E * ys + q_ * N; last = E * stage + q_ * (2 * N - N); end = E**2 * ys + f1 * N + 2 * f2 * (N + N) + f3 * N
    k = N + c * ys                                                                # Lawson: the nonlinear stage k1 = N(y*), then its second stage
    lawson = E * (ys + sp.Rational(1, 2) * N) - ys
    return [('ETDRK4: stages a, b at a fixed point', int(sp.simplify(stage - ys) != 0), 0), ('ETDRK4: stage c', int(sp.simplify(last - ys) != 0), 0),
            ('ETDRK4: the step', int(sp.simplify(end - ys) != 0), 0), ('Lawson RK4 moves off it already at stage 2', int(sp.simplify(lawson) == 0), 0)]


def species_bookkeeping():
    """K_ab = Za^2 Zb^2 / mu_a and the weights 1 / mu: conservation, equilibrium and entropy of the pair (a, b) + (b, a)."""
    M = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f'M{min(i, j)}{max(i, j)}')); vec = lambda s: sp.Matrix(sp.symbols(f'{s}1:4'))
    ma, mb, ka, T = sp.symbols('mu_a mu_b kappa T', positive=True); a, b = sp.symbols('g_a g_b', positive=True)    # g_a(u), g_b(v)
    A, B, V, W, P, Q = map(vec, ('A', 'B', 'V', 'W', 'P', 'Q'))                   # A = grad log g_a(u), B = grad log g_b(v), V(u), V(v), grad phi
    dot = lambda x, z: (x.T * M * z)[0]; Kab, Kba = ka / ma, ka / mb
    flux = a * b * (A / ma - B / mb)                                              # the bracket of Q_ab at (u, v); that of Q_ba at (v, u) is minus it
    pair = lambda fa, fb: -Kab * dot(fa, flux) + Kba * dot(fb, flux)              # int Q_ab fa-test + int Q_ba fb-test, in the variables u of a, v of b
    cons = sp.expand(pair(ma * P, mb * Q) + ka * dot(P - Q, flux))                # tests mu phi: only grad phi(u) - grad phi(v) is left
    D = A / ma - B / mb; ent = sp.simplify(sp.expand(pair(A, B) + ka * a * b * dot(D, D)))
    eq = (flux.subs(dict(zip([*A, *B], [*(-V * ma / T), *(-W * mb / T)]))) + a * b * (V - W) / T).applyfunc(sp.simplify)
    return [('momentum and energy: the pair depends on grad phi(u) - grad phi(v) only', int(cons != 0), 0), ('entropy: the pair gives -Za^2 Zb^2 D.Phi D', int(ent != 0), 0),
            ('mu theta equal: the bracket is parallel to V(u) - V(v)', sum(e != 0 for e in eq), 0)]


CHECKS = {f.__name__: f for f in (kernel_identities, massless_kernel, weak_form, measure, etd_fixed_points, species_bookkeeping)}
