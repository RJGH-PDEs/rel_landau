"""The two limits of the basis in theta, as figures: cold.png (theta -> 0, u = r / sqrt(theta)) and hot.png (theta -> infinity, s = r / theta).

Rows: energy x, equilibrium w, measure w r^(2l+2), test function phi = P r^l, trial function psi = w phi (radial parts, k = K, l = ELL).
The curves at finite theta are the solver's own basis (AxisymOperator.radial, normalised so that 4 pi int phi^2 w r^2 dr = 1);
the dashed limits are closed formulas. Run from any folder: python3 docs/notes/theta_limits/plot.py (a few seconds)."""
import sys
from math import factorial, gamma, pi, sqrt
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import eval_genlaguerre

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from juttner.axisym import AxisymOperator

K, ELL = 2, 1


def curves(theta, r):
    """x, w, w r^(2l+2), phi, psi at the radii r, from the solver."""
    X = AxisymOperator(K + 1, ELL + 1, theta, assemble=False)
    x = (X.energy.E(r) - 1) / theta
    w = np.exp(-x) / X.Z
    phi = X.radial(r)[0][ELL, K]
    return x, w, w * r**(2 * ELL + 2), phi, w * phi


def limit(x, w, v, alpha, norm):
    phi = (-1)**K * eval_genlaguerre(K, alpha, x) * v**ELL / sqrt(norm)    # (-1)^K: the solver's leading coefficient is positive
    return x, w, w * v**(2 * ELL + 2), phi, w * phi


def cold(u):
    norm = 4 * pi * (2 * pi)**-1.5 * 2**(ELL + .5) * gamma(K + ELL + 1.5) / factorial(K)
    return limit(u * u / 2, np.exp(-u * u / 2) / (2 * pi)**1.5, u, ELL + .5, norm)


def hot(s):
    return limit(s, np.exp(-s) / (8 * pi), s, 2 * ELL + 2, gamma(K + 2 * ELL + 3) / factorial(K) / 2)


# scale(theta): r = scale * v. jac: scale^3, the factor of w and psi in the scaled variable
CASES = {
    'cold': dict(title='θ → 0', thetas=[1, .3, .1, .03, .01], scale=np.sqrt, limit=cold, v='u', vdef='u = r/√θ', jac='θ$^{3/2}$',
                 rmax=1.5, rmax_measure=6, vmax=5, xmax=10,
                 labels=['$u^2/2$', '$(2π)^{-3/2}\\, e^{-u^2/2}$', '$∝ u^{2l+2}\\, e^{-u^2/2}$',
                         f'$∝ L_{K}^{{({2 * ELL + 1}/2)}}(u^2/2)\\; u^{ELL}$', f'$∝ L_{K}^{{({2 * ELL + 1}/2)}}(u^2/2)\\; u^{ELL}\\, e^{{-u^2/2}}$']),
    'hot': dict(title='θ → ∞', thetas=[1, 3, 10, 30], scale=lambda t: t, limit=hot, v='s', vdef='s = r/θ', jac='θ$^3$',
                rmax=30, rmax_measure=120, vmax=12, xmax=12,
                labels=['$s$', '$e^{-s}/(8π)$', '$∝ s^{2l+2}\\, e^{-s}$',
                        f'$∝ L_{K}^{{({2 * ELL + 2})}}(s)\\; s^{ELL}$', f'$∝ L_{K}^{{({2 * ELL + 2})}}(s)\\; s^{ELL}\\, e^{{-s}}$']),
}


def figure(name):
    c = CASES[name]; T = c['thetas']; colors = plt.cm.viridis(np.linspace(.88, .05, len(T)))
    names = ['Energy', 'Equilibrium', f'Measure (l = {ELL})', f'Test function (k = {K}, l = {ELL})', f'Trial function (k = {K}, l = {ELL})']
    left = ['x = (γ − 1)/θ', 'w', 'w r$^{2l+2}$', 'φ', 'ψ = w φ']
    right = ['x', c['jac'] + ' w', f"{c['jac']} w {c['v']}$^{{2l+2}}$", 'φ', c['jac'] + ' ψ']
    ylim = [(0, c['xmax']), None, None, (-2.5, 7), None]
    fig, ax = plt.subplots(5, 2, figsize=(11, 18))
    v = np.linspace(0, c['vmax'], 3000); lim = c['limit'](v)
    for t, color in zip(T, colors):
        h = c['scale'](t); in_v = list(curves(t, h * v))
        in_v[1], in_v[4] = in_v[1] * h**3, in_v[4] * h**3
        in_v[2] = in_v[1] * v**(2 * ELL + 2)
        for i in range(5):
            r = np.linspace(0, c['rmax_measure'] if i == 2 else c['rmax'], 3000)
            ax[i, 0].plot(r, curves(t, r)[i], color=color, lw=2, label=f'θ = {t}')
            ax[i, 1].plot(v, in_v[i], color=color, lw=2)
        print(name, f'theta = {t}: max |curve - limit| / max |limit| on [0, {c["vmax"]}]:',
              ' '.join(f'{abs(a - b).max() / abs(b).max():.4f}' for a, b in zip(in_v, lim)))
    for i in range(5):
        line, = ax[i, 1].plot(v, lim[i], '--', color='crimson', lw=2)
        ax[i, 0].set(xlim=(0, c['rmax_measure'] if i == 2 else c['rmax']), xlabel='r', ylabel=left[i], title=names[i])
        ax[i, 1].set(xlim=(0, c['vmax']), xlabel=c['vdef'], ylabel=right[i], title='limit: ' + c['labels'][i])
        ax[i, 1].title.set_color('crimson')
        for a in ax[i]:
            if ylim[i]:
                a.set_ylim(ylim[i])
            a.axhline(0, color='k', lw=.6); a.grid(alpha=.25)
    handles, labels = ax[0, 0].get_legend_handles_labels()
    fig.suptitle(f"The basis as {c['title']}: in r (left) and in {c['vdef']} (right)", fontsize=14, y=.995)
    fig.legend(handles + [line], labels + ['limit'], loc='upper center', ncol=len(T) + 1, frameon=False, bbox_to_anchor=(.5, .985))
    fig.tight_layout(rect=(0, 0, 1, .965)); fig.savefig(HERE / f'{name}.png', dpi=130); plt.close(fig)


if __name__ == '__main__':
    for name in CASES:
        figure(name)
