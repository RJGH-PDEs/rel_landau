"""The numbers of juttner/layers.py `layer`, computed with the table of the lesson note (docs/notes/quadrature_lesson/lesson.tex, Theorem
"The five numbers") instead of integrating the vector spherical harmonics around the pole. Nothing in juttner/ uses this file.

At equal nodes in s = 1 - c the two are the same sum: the table has done the integral over the azimuth by hand."""
import numpy as np

from juttner.harmonics import legendre
from juttner.round import kernel_scalars, tanh_sinh


def components(rp, rq, s):
    """k_1 .. k_5 of the relativistic kernel, e.Phi e', e.Phi t, n.Phi e', n.Phi t, h.Phi h, at c = 1 - s."""
    c, sn, d = 1 - s, np.sqrt(s * (2 - s)), rp - rq
    rho, rho_tau, lam = kernel_scalars(rp, rq, s)
    ey, epy = d + rq * s, d - rp * s                                    # e.(p - q), e'.(p - q); n.(p - q) = -rq sn, t.(p - q) = -rp sn
    a = rho * rp * rq
    return (lam * (rho_tau * c - ey * epy + a * (1 + c * c)),
            lam * sn * (-rho_tau + rp * ey - a * c),
            lam * sn * (rho_tau + rq * epy + a * c),
            lam * (rho_tau * c - rp * rq * sn**2 - a * sn**2),
            lam * rho_tau)


def five(rp, rq, N, n_c=121):
    """The table: red -> red, blue -> red, red -> blue, blue -> blue, green -> green, each [l, pair], l < N. For l = 0 only the first is not 0."""
    s, w = tanh_sinh(n_c); c, sn = 1 - s, np.sqrt(s * (2 - s))
    k1, k2, k3, k4, k5 = (2 * np.pi * w * k for k in components(rp[:, None], rq[:, None], s))          # [pair, c]
    P, D, DD = legendre(N, c); g = c * D - sn**2 * DD                                                   # [l, c]
    l = np.arange(N)[:, None]; NN = np.where(l > 0, l * (l + 1), 1)
    return P @ k1.T, -(sn * D) @ k2.T, (sn * D) @ k3.T / NN, (g @ k4.T + D @ k5.T) / NN, (g @ k5.T + D @ k4.T) / NN


def layer(rp, rq, N, n_c=121, M=None):
    """Same arguments and results as juttner.layers.layer (M, its azimuthal nodes, is not needed): the table in the basis V, W, X.
    With B the columns of V, W in (red, blue), B = [[-(l + 1), l], [1, 1]], the matrix in (V, W) is B^-1 [table] B."""
    rr, rb, br, bb, xX = five(rp, rq, N, n_c); l = np.arange(N)[:, None]
    out = []
    for a, b in ((-(l + 1), 1), (l, 1)):                                # V, W = a red + b blue
        red, blue = a * rr + b * rb, a * br + b * bb
        out += [(l * blue - red) / (2 * l + 1), (red + (l + 1) * blue) / (2 * l + 1)]
    vV, vW, wV, wW = out
    vW[0] = wV[0] = wW[0] = 0                                           # V_0 = -e, W_0 = X_0 = 0
    return vV, vW, wV, wW, xX
