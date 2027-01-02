"""The beams of Fig. 6 of arXiv:1902.10241: p = +-2, theta_b = 0.15, until t = 275 (theirs: 550).   python3 fig6_run.py n L theta | check
Only even degrees are nonzero, so only those are built, without the blocks that the selection rules make zero."""
import os; os.environ['BEAMS'] = 'fig6'
from common import *
import time
from scipy.integrate import solve_ivp
from juttner import layers


class Even:
    """J(y) = T y with T symmetric in (s, r), on the even degrees: y [k, l / 2] flat."""

    def __init__(self, V):
        n, L = V.n, V.L; raw = layers.parts(V, V); self.n, self.m, self.b = n, (L+1)//2, []
        rs = lambda i, s: range(abs(i-s), min(i+s, L-1)+1, 2)
        for i in range(0, L, 2):
            t = {(s, r): np.subtract(*raw(i, s, r)) for s in range(0, L, 2) for r in rs(i, s)}
            for s in range(0, L, 2):
                B = np.concatenate([(t[s, r]+t[r, s].transpose(0, 2, 1))/2 for r in rs(i, s)], 2)
                if i == 0: B[:2] = 0                                     # mass and energy
                self.b.append((i//2, s//2, np.array(rs(i, s))//2, B.reshape(n*n, -1)))

    def __call__(self, y):
        n, m = self.n, self.m; y = y.reshape(n, m); J = np.empty((n, m, n, m))
        for i, s, r, B in self.b: J[:, i, :, s] = (B @ y[:, r].T.ravel()).reshape(n, n)
        return J.reshape(n*m, -1)


if __name__ == '__main__':
    if sys.argv[1] == 'check':
        V = AxisymOperator(10, 10, .6); Q = Even(V); y = project(V); y[:, 1::2] = 0; d = V(y); e = y[:, ::2].ravel(); e = (Q(e) @ e).reshape(10, 5)
        print('even blocks against AxisymOperator, 10 x 10:', f'{abs(d[:, ::2]-e).max()/abs(d).max():.0e}'); sys.exit()
    n, L, th = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]); s = time.time(); V = AxisymOperator(n, L, th, assemble=False); Q = Even(V); y0 = project(V)[:, ::2].ravel(); tb = time.time()-s
    times = np.unique(np.r_[0, .05, .5, 5, 25, 100, 275, np.geomspace(.01, 275, 20)]); s = time.time()
    o = solve_ivp(lambda t, y: Q(y) @ y, (0, 275), y0, 'Radau', times, jac=lambda t, y: 2*Q(y), rtol=1e-7, atol=1e-11*np.linalg.norm(y0)); te = time.time()-s
    if not o.success: raise RuntimeError(o.message)
    y = o.y.T.reshape(-1, n, (L+1)//2); np.savez(HERE/f'fig6_{n}_{L}_{th:g}.npz', y=y, t=o.t); c = np.zeros((len(o.t), n, L)); c[:, :, ::2] = y; f = field(V, c); M, _, E = V.moments(c)
    eq = np.exp(-(np.sqrt(1+r*r)-1)/TE)/(4*np.pi*TE*kve(2, 1/TE)); eq = eq[:, None]*np.ones(len(mu)); k = [int(np.argmin(abs(o.t-x))) for x in (0, .05, .5, 5, 25, 100, 275)]
    print(f'theta {th:g}, {n} x {L} ({len(y0)} even functions): build {tb:.0f} s, evolve {te:.0f} s; err t = 0 {nrm(f[0]-EX)/nrm(EX):.1e}; drift M {np.ptp(M)/M[0]:.0e}, E {np.ptp(E)/E[0]:.0e}; theta_eq {TE:.4f}')
    for name, v in (('t', o.t), ('distance to the Juttner', [nrm(x-eq)/nrm(eq) for x in f]), ('min f / max f', [x.min()/x.max() for x in f])): print(f'   {name:24s}', *(f'{v[j]:8.1e}' for j in k), flush=True)
