"""One style for every figure (the style of the Coulomb code, coulomb_landau, landau/plotting.py)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

INK, INK2, GRID, SHADE = '#191919', '#666666', '#e4e2dd', '#f0efec'
BLUE, AQUA, YELLOW, VIOLET = '#2a78d6', '#1baf7a', '#eda100', '#4a3aa7'         # different things, in this order
RAMP = ['#86b6ef', '#5598e7', '#2a78d6', '#1c5cab', '#0d366b']                  # ordered things: n, l or time
plt.rcParams.update({'font.size': 10, 'text.color': INK, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.edgecolor': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'mathtext.fontset': 'cm', 'axes.titlesize': 11, 'axes.titlelocation': 'left',
                     'savefig.dpi': 180})

def panels(n=1, w=10, h=4, **k):
    fig, ax = plt.subplots(1, n, figsize=(w, h), layout='constrained', **k)
    for x in np.atleast_1d(ax):
        x.grid(color=GRID, lw=.8); x.set_axisbelow(True)
    return fig, ax

def save(fig, path):
    path.parent.mkdir(exist_ok=True); fig.savefig(path); plt.close(fig)


def table(path):
    return np.genfromtxt(path, delimiter=',', names=True, deletechars='')


def write(path, header, rows):
    """A csv file with 10 significant digits."""
    path.parent.mkdir(exist_ok=True)
    with open(path, 'w') as f:
        f.write(','.join(header) + '\n')
        f.writelines(','.join(v if isinstance(v, str) else f'{v:.10g}' for v in r) + '\n' for r in rows)

