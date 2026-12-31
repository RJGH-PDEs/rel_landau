from common import *
print('theta_eq', TE, 'mass', (W*EX).sum(), '|f|', nrm(EX), flush=True)
for th in (.15, .2, .25, .3, TE):
    V = AxisymOperator(32, 40, th, assemble=False); c = project(V)      # nested: truncate
    A = V.radial(r)[0]; Y = zonal(40, mu)[0]; lw = np.exp(logw(V, r))
    print(f'theta {th:.3f}; columns L = 12 16 20 24 28 32 40')
    for n in (8, 12, 16, 20, 24, 32):
        print(f'  n {n}', *(f"{nrm(np.einsum('kl,lkr,lm->rm', c[:n,:L], A[:L,:n], Y[:L], optimize=True)*lw[:,None]-EX)/nrm(EX):.0e}" for L in (12, 16, 20, 24, 28, 32, 40)), flush=True)
