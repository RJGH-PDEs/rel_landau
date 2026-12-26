"""Where does the kink at equal radii appear? (lesson.tex, section "Outlook: the Boltzmann operator")

1. Massless Boltzmann, sigma = 1: the gain term with all the angles done, as a function of r with rho = 1 fixed. A polynomial fitted on r < rho
   must predict r > rho: there is no kink.
2. The kernel 1 - c has only two nonzero numbers, 4 pi and -4 pi/3 (degrees 0 and 1).
3. One radial integral, over rho in [0, 4] with r = 1, by Gauss rules with and without a split at rho = 1, for three kernels: massless Boltzmann
   gain, the collision rate of Boltzmann with mass (sigma = 1, so the loss term), and one scalar piece (Lambda rho tau) of the relativistic Landau kernel.
   The gain term of Boltzmann with mass is not tested.

The gain formula is that of rel_boltz/exact/exact_tensor.py (copied, not imported). Run from any folder (< 1 s):
python3 docs/notes/quadrature_lesson/kink_test.py"""
import sys
from pathlib import Path
import numpy as np
from numpy.polynomial import Chebyshev
from numpy.polynomial.legendre import leggauss
from scipy.special import eval_genlaguerre, eval_legendre

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from juttner.round import kernel_scalars, tanh_sinh

x, wx = leggauss(20); c, wc = leggauss(40); s, ws = tanh_sinh(121)


def gain(k, l, lu, r, rho):
    """Gain term: xi = r e_z, zeta of radius rho; test L_k^(2l+2)(|xi'|) |xi'|^l P_l, and P_lu on the direction of zeta."""
    E = r + rho; P = np.sqrt(r * r + rho * rho + 2 * r * rho * c)
    out = (E + P[:, None] * x) / 2                                       # |xi'|
    cs = np.clip((P[:, None] + E * x) / 2 / out, -1, 1)                  # its cosine with P
    a = 2 * np.pi * (eval_genlaguerre(k, 2 * l + 2, out) * out**l * eval_legendre(l, cs)) @ wx
    return 2 * np.pi * wc @ ((1 - c) * a * eval_legendre(l, (r + rho * c) / P) * eval_legendre(lu, c))


def massive(r, q, l=2):
    """Number of degree l of sqrt((p.q)^2 - 1)/(p0 q0), four-vectors, m = 1; p.q - 1 is written without cancellation."""
    g, h = np.sqrt(1 + r * r), np.sqrt(1 + q * q); a = (r - q)**2 / (g * h + r * q + 1) + r * q * s
    return 2 * np.pi * ws @ (np.sqrt(a * (a + 2)) / (g * h) * eval_legendre(l, 1 - s))


def landau(r, q, l=2):
    _, rho_tau, lam = kernel_scalars(np.array([[r]]), np.array([[q]]), s[None])
    return 2 * np.pi * ws @ ((lam * rho_tau)[0] * eval_legendre(l, 1 - s))


def radial(f, n, split):
    y, w = leggauss(n); total = 0
    for a, b in ((0, 1), (1, 4)) if split else ((0, 4),):
        q = (a + b) / 2 + (b - a) / 2 * y
        total += (b - a) / 2 * sum(wi * f(1., qi) * qi**2 * np.exp(-qi) for qi, wi in zip(q, w))
    return total


if __name__ == '__main__':
    bad = 0
    for k, l, lu in ((1, 1, 1), (2, 2, 2), (2, 3, 1), (1, 4, 4)):
        d = k + l + 3; f = lambda r: np.array([gain(k, l, lu, t, 1.) for t in r])
        left, right = np.linspace(.2, .95, 3 * d), np.linspace(1.05, 1.6, 9)
        fit = Chebyshev.fit(left, f(left), d, domain=[.2, 1.6])
        e = abs(fit(right) - f(right)).max() / abs(f(right)).max(); bad += e > 1e-9
        print(f'1  massless gain (k, l, l_u) = {k, l, lu}: fitted on r < rho, relative error at r > rho {e:.0e}')
    num = np.array([wc @ ((1 - c) * eval_legendre(l, c)) / 2 for l in range(6)]); bad += abs(num - [1, -1 / 3, 0, 0, 0, 0]).max() > 1e-14
    print('2  numbers of 1 - c, divided by 4 pi:', np.round(num, 12) + 0.)
    for name, f in (('massless Boltzmann, gain', lambda r, q: gain(1, 2, 2, r, q)), ('Boltzmann with mass, rate', massive), ('relativistic Landau', landau)):
        ref = radial(f, 60, True)
        no, yes = ([abs(radial(f, n, sp) / ref - 1) for n in (8, 16, 32)] for sp in (False, True)); bad += yes[-1] > 1e-13
        print(f'3  {name:26s} 8, 16, 32 points per piece: no split', *(f'{e:.0e}' for e in no), '| split', *(f'{e:.0e}' for e in yes))
    print('all pass' if not bad else f'{bad} FAILED'); sys.exit(bool(bad))
