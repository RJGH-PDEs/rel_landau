"""Structural checks: identities the operators satisfy, and comparisons with independent codes or formulas. Each check returns
[(what, measured value, bound)] and passes if value <= bound. They condense the checks of experiments/juttner_blobs/checks.py,
experiments/juttner_species/checks.py, spitzer.py and experiments/juttner_builder/check.py, which print more and at larger sizes."""
import sys
from pathlib import Path

import numpy as np
from scipy.constants import c, e, epsilon_0, m_e
from scipy.special import kve

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from juttner import units  # noqa: E402
from juttner.axisym import AxisymOperator  # noqa: E402
from juttner.evolve import evolve  # noqa: E402
from juttner.full import FullOperator  # noqa: E402
from juttner.plotting import table  # noqa: E402
from juttner.round import RoundOperator  # noqa: E402
from juttner.check import brute  # noqa: E402
from juttner.species import Mixture, halves  # noqa: E402

rel = lambda a, b: float(abs(a - b).max() / abs(b).max())
h = lambda th: kve(3, 1 / th) / kve(2, 1 / th)                                 # enthalpy per particle, m = 1


def log_juttner(p, U, th):
    """Jüttner of lab mass 1, temperature th, four-velocity U (3-vector), at points p [..., 3]."""
    U = np.asarray(U, float); U0 = np.sqrt(1 + U @ U)
    return -(U0 * np.sqrt(1 + (p * p).sum(-1)) - p @ U - 1) / th - np.log(U0 * 4 * np.pi * th * kve(2, 1 / th))


def log_weight(p, th, Z):
    return -(np.sqrt(1 + (p * p).sum(-1)) - 1) / th - np.log(Z)


def coulomb():
    """The round operator against the Coulomb paper's (an independent code), with the Coulomb kernel and as theta -> 0."""
    b = table(ROOT / 'experiments' / 'juttner_relaxation' / 'coulomb_rates_n12.csv')['rate']
    rates = lambda X: np.sort(np.linalg.eigvalsh((lambda D: (D + D.T) / 2)(X.linearized()))[2:])
    a = np.sort(np.linalg.eigvalsh(RoundOperator(12, 'coulomb', 1.).linearized()[2:, 2:]))
    r = [float(abs(rates(RoundOperator(12, 'relativistic', t)) * t**1.5 / b - 1).max()) for t in (.01, .001)]
    return [('Coulomb kernel: decay rates against the Coulomb paper', float(abs(a / b - 1).max()), 1e-12),
            ('theta = 0.001: rates x theta^1.5 against Coulomb', r[1], 3e-2),
            ('the same difference is linear in theta: |ratio / 10 - 1|', abs(r[0] / r[1] / 10 - 1), .1)]


def builders():
    """layers (1D angular integrals) against quadrature (all the angles); the round operator inside the axisymmetric one."""
    A, B = AxisymOperator(6, 5, .5, builder='quadrature', workers=1), AxisymOperator(6, 5, .5)
    R = RoundOperator(6, 'relativistic', .5)
    return [('layers against quadrature: T', rel(B.T, A.T), 1e-13), ('invariant rows, quadrature', float(A.residual), 1e-14),
            ('invariant rows, layers', float(B.residual), 1e-14), ('Q(w, w)', float(abs(B.T[:, 0, 0]).max() / abs(B.T).max()), 1e-13),
            ('coupling between different l', float(B.coupling()), 1e-12), ('l = 0 block against RoundOperator', rel(B.Q[:, 0, :, 0, :, 0], R.Q), 1e-11)]


def full_small():
    """3D: the m = 0 part, conservation, equilibrium, and the moments of a Jüttner drifting in a general direction."""
    n, L, th = 6, 5, .8; X = FullOperator(n, L, th); rng = np.random.default_rng(0)
    cols = [l * l + l for l in range(L)]; f = np.zeros((n, L * L)); f[:, cols] = rng.standard_normal((n, L))
    q = X(f); w = np.zeros((n, L * L)); w[0, 0] = 1; Q = X(rng.standard_normal((n, L * L))); top = abs(Q).max()
    U, tb = np.array([.3, -.2, .25]), .7; U0 = np.sqrt(1 + U @ U)
    M, P, E = X.moments(X.grid.project(lambda p: log_juttner(p, U, tb) - log_weight(p, th, X.axi.Z)))
    return [('m = 0 data against AxisymOperator', rel(q[:, cols], AxisymOperator(n, L, th)(f[:, cols])), 1e-13),
            ('m = 0 data: output at m != 0', float(abs(np.delete(q, cols, 1)).max() / abs(q).max()), 1e-14),
            ('invariant rows before set to 0', float(X.residual), 1e-14),
            ('rows of 1, p, gamma for random data', float(max(abs(Q[0, :4]).max(), abs(Q[1, 0])) / top), 1e-15),
            ('Q(w, w)', float(abs(X(w)).max() / top), 1e-13),
            ('drifting Jüttner: mass, momentum, energy against the closed form',
             float(max(abs(M - 1), abs(P - h(tb) * U).max(), abs(E - (h(tb) * U0 - tb / U0)))), 1e-12)]


def rotation():
    """Two beams along x in 3D (all m) against the same beams along z with the axisymmetric operator, rotated."""
    n, L, th = 10, 10, .80482; X, A = FullOperator(n, L, th), AxisymOperator(n, L, th); T = np.r_[0, .5, 2, 8, 30]
    beams = lambda e: (lambda p: np.logaddexp(*[np.log(.5) + log_juttner(p, s * np.array(e), .4) for s in (1, -1)]) - log_weight(p, th, A.Z))
    g3 = evolve(X, X.grid.project(beams([1., 0, 0])), T, scheme='etd')
    ga = evolve(A, A.project(lambda r, mu: beams([0, 0, 1.])(np.stack([r * np.sqrt(1 - mu**2), 0 * r * mu, r * mu], -1))), T, scheme='etd')
    G = X.grid; P = G.points(); r = np.sqrt((P * P).sum(-1)); worst = 0
    for j in range(len(T)):
        ha = A.ratio_at(ga[j], r, P[..., 0] / r); worst = max(worst, np.sqrt(G.mean((G.ratio(g3[j]) - ha)**2) / G.mean(ha**2)))
    return [('beams along x (3D) against along z (axisymmetric), t <= 30', float(worst), 1e-8)]


def cross(tp, tq):
    Xp, Xq = (AxisymOperator(5, 4, t, assemble=False) for t in (tp, tq)); a, b = halves(Xp, Xq), brute(Xp, Xq)
    return [(f'theta = {tp}, {tq}: layers against all the angles', float(max(abs(x - y).max() for x, y in zip(a, b)) / abs(b[0]).max()), 1e-13)]


def species_cross():
    """The cross tensors, layers against all the angles, for two different bases."""
    return cross(.3, .9)


def species_cross_cold():
    """The same, one species much colder in its own units (two checks, to run at the same time)."""
    return cross(.05, .6)


def species_structure():
    """Mixture: one species, conservation, equilibrium, symmetry and sign of the linearised operator."""
    n, L = 6, 5; rng = np.random.default_rng(1); X = AxisymOperator(n, L, .7); out = []
    F = rng.normal(size=(1, n * L)) * .1; F[0, 0] = 1
    out.append(('one species against AxisymOperator', rel(Mixture([1], [1], [1], n, L, T=.7)(F)[0], X(F[0].reshape(n, L)).ravel()), 1e-13))
    F = rng.normal(size=(2, n * L)) * .1; F[:, 0] = .6, .4
    out.append(('identical species: the sum against one species', rel(Mixture([1, 1], [1, 1], [.6, .4], n, L, T=.7)(F).sum(0), X(F.sum(0).reshape(n, L)).ravel()), 1e-13))
    for mu, Z in ((4, 1), (25, 2)):
        M = Mixture([1, mu], [1, Z], [.7, 1.3], n, L, T=.4, exact=False); E = M.equilibrium()
        F = rng.normal(size=(2, n * L)) * .1 + E; dF = M(F); top = abs(dF).max(); mom, en = M.totals(dF)
        out.append((f'mu = {mu}, Z = {Z}: d/dt of masses, momentum, energy (rows as computed)', float(max(abs(dF[:, 0]).max(), abs(mom), abs(en)) / top), 1e-12))
        out.append((f'mu = {mu}, Z = {Z}: B(E, E)', float(abs(M(E)).max() / top), 1e-12))
        D = M.linear(); s = np.repeat(np.sqrt(M.n_dens), n * L); D = D / s[:, None] * s; lam = np.linalg.eigvalsh((D + D.T) / 2)
        out.append((f'mu = {mu}, Z = {Z}: asymmetry of the linearised operator', float(abs(D - D.T).max() / abs(D).max()), 1e-12))
        out.append((f'mu = {mu}, Z = {Z}: its most negative eigenvalue', float(max(-lam.min(), 0) / lam.max()), 1e-13))
    return out


def spitzer():
    """The energy-exchange rate of two cold Jüttners against Spitzer's: tests K_ab, which conservation and equilibrium cannot see."""
    out = []
    for name, mu, Z in (('electron-proton', units.MU_PROTON, 1.), ('electron-alpha', units.MU_ALPHA, 2.)):
        d = []
        for s in (1e-3, 1e-4):
            T = (2 * s, s); M = Mixture([1, mu], [1, Z], [1, 1], 16, 2, T0=T)
            dW = M.kinetic(M(np.array([M.juttner(a, T[a]) for a in range(2)])))[0]
            d.append(dW / (4 / np.sqrt(2 * np.pi) * Z**2 * (T[1] - T[0]) / (mu * (T[0] + T[1] / mu)**1.5)) - 1)
        out += [(f'{name}, T ~ 1e-4: exchange rate / Spitzer - 1', float(abs(d[1])), 5e-5),
                (f'{name}: the difference is proportional to T: |ratio / 10 - 1|', float(abs(d[0] / d[1] / 10 - 1)), .05)]
    return out


def time_unit():
    """juttner/units.time_unit: the rate checked by spitzer(), 4 / sqrt(2 pi) (T_i - T_e) / (mu T_e^(3/2)), against Braginskii's 3 (m_e / m_i) n k (T_i - T_e) / tau_e in SI."""
    n, log, kT, dT = 1e19, 15., 100., 1.                                          # m^-3, -, eV, eV
    tau = 3 * (4 * np.pi * epsilon_0)**2 * np.sqrt(m_e) * (kT * e)**1.5 / (4 * np.sqrt(2 * np.pi) * n * log * e**4)
    si = 3 / units.MU_PROTON * n * dT * e / tau                                    # W / m^3
    code = 4 / np.sqrt(2 * np.pi) * units.theta(dT) / (units.MU_PROTON * units.theta(kT)**1.5) * n * m_e * c**2 / units.time_unit(n, log)
    return [('the time unit: energy exchange rate against Braginskii, SI', float(abs(code / si - 1)), 1e-8)]


CHECKS = {c.__name__: c for c in (coulomb, builders, full_small, rotation, species_cross, species_cross_cold, species_structure, spitzer, time_unit)}
