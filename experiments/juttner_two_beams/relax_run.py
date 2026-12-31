from common import *
from scipy.integrate import solve_ivp
n, L, th = 24, 20, .25; V = AxisymOperator(n, L, th); c0 = project(V)
ev = (np.arange(n)[:, None]*L + np.arange(0, L, 2)).ravel(); T = V.T[np.ix_(ev, ev, ev)].copy(); y0 = c0.ravel()[ev]
times = np.unique(np.concatenate([[0, .075, .5, 1, 2, 5, 10], np.geomspace(.005, 20, 60)]))
o = solve_ivp(lambda t, y: (T @ y) @ y, (0, times[-1]), y0, 'Radau', times, jac=lambda t, y: 2*T @ y, rtol=1e-9, atol=1e-12*np.linalg.norm(y0))
c = np.zeros((len(o.t), n*L)); c[:, ev] = o.y.T; np.savez(HERE/'relax.npz', c=c.reshape(-1, n, L), t=o.t); print(o.message)
