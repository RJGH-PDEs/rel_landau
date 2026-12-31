"""Growth rates of the l = 0 operator linearised at the exact equilibrium J(theta_eq), on bases of weight theta <= theta_eq."""
from common import *
from juttner.round import RoundOperator, values
eq = np.exp(-(np.sqrt(1+r*r)-1)/TE); eq /= W.sum(1) @ eq
for th in (.25, .2):
    for n, L in ((20, 20), (24, 20), (32, 24)):
        d = np.load(HERE/f'r_{th:g}_{n}_{L}.npz'); print(f'run theta {th} {n}x{L} against exact J:', *(f'{nrm(a-eq[:,None])/nrm(eq[:,None]*np.ones(len(mu))):.0e}' for a in d['f']))
print('theta/theta_eq | n: largest real part of the spectrum (without the two zeros), residual |Q(J,J)|/|J|')
for q in (.52, .55, .6, .69, .75, .8, .9, 1.):
    out = []
    for n in (12, 16, 24, 32, 48):
        V = RoundOperator(n, theta=q*TE); x = V.grid.x; c = V.grid.P @ V.grid.weighted(-x*(q-1))
        c /= c[0]; J = 2*V.Q @ c; ev = np.linalg.eigvals(J[2:, 2:])                                       # mass and energy fixed
        out.append(f'{ev.real.max():+.1e} ({np.linalg.norm(V(c[:,None]))/np.linalg.norm(c):.0e})')
    print(f'{q:4.2f} |', '  '.join(out), flush=True)
