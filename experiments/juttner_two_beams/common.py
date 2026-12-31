"""Two beams p = +-1, theta_b = 0.1, total density 1: the convergence test of Daniel, Taitano and Chacon, arXiv:1902.10241, sec. 5.2.2."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parents[1]))
import numpy as np
from scipy.special import kve
from scipy.optimize import brentq
from juttner.axisym import AxisymOperator
U, TB = 1., .1; U0 = np.sqrt(1+U*U); H = lambda T: kve(3, 1/T)/kve(2, 1/T)
TE = brentq(lambda T: H(T)-T-(H(TB)*U0-TB/U0), .05, 20)
C = -np.log(U0*4*np.pi*TB*kve(2, 1/TB))
def logf(r, mu):
    g = np.sqrt(1+r*r); return np.logaddexp(-(U0*g-U*r*mu-1)/TB, -(U0*g+U*r*mu-1)/TB) + C - np.log(2)
gl = np.polynomial.legendre.leggauss
t, w = gl(400); r = 6*(t+1); mu, wm = gl(160); W = (6*w*4*np.pi*r*r)[:, None]*wm/2; EX = np.exp(logf(r[:, None], mu))
nrm = lambda a: np.sqrt((W*a*a).sum())
logw = lambda V, r: -(np.sqrt(1+r*r)-1)/V.theta - np.log(V.Z)
project = lambda V: V.project(lambda r, m: logf(r, m)-logw(V, r), n_a=160)
from juttner.harmonics import zonal
def field(V, c):                       # c [..., n, L] -> f on (r, mu)
    A = V.radial(r)[0]; Y = zonal(V.L, mu)[0]
    return np.einsum('...kl,lkr,lm->...rm', c, A, Y, optimize=True)*np.exp(logw(V, r))[:, None]
