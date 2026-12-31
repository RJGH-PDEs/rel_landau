"""python3 run.py theta n L [n L ...]"""
from common import *
import time
from scipy.integrate import solve_ivp
times = np.array([0, .075, .15, .5, 2., 10., 50.]); th = float(sys.argv[1])
for n, L in np.array(sys.argv[2:], int).reshape(-1, 2):
    s = time.time(); V = AxisymOperator(n, L, th); c0 = project(V); odd = abs(c0[:, 1::2]).max()
    ev = (np.arange(n)[:, None]*L + np.arange(0, L, 2)).ravel(); T = V.T[np.ix_(ev, ev, ev)].copy(); del V.T, V.Q; tb = time.time()-s
    s = time.time(); y0 = c0.ravel()[ev]; rhs = lambda t, y: (T @ y) @ y
    o = solve_ivp(rhs, (0, times[-1]), y0, 'Radau', times, jac=lambda t, y: 2*T @ y, rtol=1e-8, atol=1e-11*np.linalg.norm(y0)); te = time.time()-s
    c = np.zeros((o.y.shape[1], n*L)); c[:, ev] = o.y.T; c = c.reshape(-1, n, L); f = field(V, c); M, _, E = V.moments(c)
    np.savez(HERE/f'r_{th:g}_{n}_{L}.npz', f=f, t=o.t, build=tb, evolve=te)
    print(f'theta {th:g} {n} x {L} ({len(ev)} even functions): build {tb:.1f} s, evolve {te:.1f} s, {len(o.t)}/{len(times)} times, odd {odd:.0e}, err t=0 {nrm(f[0]-EX)/nrm(EX):.1e}, drift M {np.ptp(M)/M[0]:.0e} E {np.ptp(E)/E[0]:.0e}, min/max', *(f'{a.min()/a.max():.0e}' for a in f), flush=True)
