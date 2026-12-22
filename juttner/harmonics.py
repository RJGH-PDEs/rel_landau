"""Spherical harmonics, Legendre functions, the selection rules and the Gaunt coefficients (shared by axisym, layers, full, species)."""
import numpy as np
import scipy.sparse as sparse
from numpy.polynomial.legendre import leggauss
from scipy.special import gammaln, lpmv


def legendre(N, z):
    """P_nu, P_nu', P_nu'' for nu < N at z (any |z| <= 1, no division by 1 - z^2): [nu, ...]."""
    P, D, DD = (np.zeros((N,) + np.shape(z)) for _ in range(3)); P[0] = 1
    if N > 1:
        P[1], D[1] = z, 1
    for n in range(1, N - 1):
        P[n + 1] = ((2 * n + 1) * z * P[n] - n * P[n - 1]) / (n + 1)
        D[n + 1] = D[n - 1] + (2 * n + 1) * P[n]
        DD[n + 1] = DD[n - 1] + (2 * n + 1) * D[n]
    return P, D, DD


def zonal(L, mu):
    """The harmonics of m = 0, Yhat_{l,0} = sqrt(2l + 1) P_l(mu), and their derivatives in mu, l < L: [l, ...]."""
    P, D, _ = legendre(L, mu); c = np.sqrt(2 * np.arange(L) + 1).reshape((L,) + (1,) * np.ndim(mu))
    return c * P, c * D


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
    """The selection rules of rotations and parity (long, sec:rot): the other blocks of the tensor are 0."""
    return (li + ls + lr) % 2 == 0 and abs(ls - lr) <= li <= ls + lr


def triples(L, half=False):
    """The allowed (l_i, l_s, l_r), all < L; half: only l_s >= l_r (enough for a tensor symmetric in (s, r))."""
    return [(i, s, r) for i in range(L) for s in range(L) for r in range(s + 1 if half else L) if allowed(i, s, r)]


def sparse_gaunt(L):
    """{(l_i, l_s, l_r): csr matrix [(m_i, m_s), m_r]} of the integrals of three real orthonormal harmonics, l_s >= l_r (Coulomb code)."""
    x, w = leggauss(2 * L); M = 4 * L; phi = 2 * np.pi * np.arange(M) / M
    Y = [np.array([harmonic_constant(l, m) * lpmv(abs(m), l, x) for m in range(-l, l + 1)]) for l in range(L)]
    trig = np.array([np.cos(m * phi) if m >= 0 else np.sin(-m * phi) for m in range(1 - L, L)])
    T = np.einsum('ax,bx,cx->abc', trig, trig, trig, optimize=True) * 2 * np.pi / M
    T[abs(T) < 1e-12] = 0
    out = {}
    for i, s, r in triples(L, half=True):
        block = T[L - 1 - i:L + i, L - 1 - s:L + s, L - 1 - r:L + r]
        a, b, c = np.nonzero(block)
        v = np.einsum('zx,zx,zx,x->z', Y[i][a], Y[s][b], Y[r][c], w) * block[a, b, c]
        keep = abs(v) > 1e-13
        out[i, s, r] = sparse.csr_matrix((v[keep], (a[keep] * (2 * s + 1) + b[keep], c[keep])), shape=((2 * i + 1) * (2 * s + 1), 2 * r + 1))
    return out
