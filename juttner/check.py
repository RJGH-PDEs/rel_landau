"""The independent check of juttner/layers.py: the same tensors by a quadrature in all the angles (slow, small sizes).

p: the radial rule outside, mu_p by Gauss-Legendre, its azimuth free (axisymmetry). q: in spherical coordinates about e_p: the radius split at
the kink |q| = |p|, s = 1 - e_p.e_q by tanh-sinh (the 1/|p - q| singularity), the azimuth beta about e_p by the trapezoid rule (a trigonometric
polynomial: exact). y = p - q is formed without cancellation.

What it checks is the reduction of the angular integrals to one dimension. The radial rule, the nodes in s and the scalars of the kernel
(juttner/round.py) are shared with layers.py: their references are paper/audit/tensor.py (radial_rule_*, angular_nodes) and basis.py (kernel_code)."""
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
from scipy.special import roots_legendre

from juttner.harmonics import zonal
from juttner.round import inner_rule, kernel_scalars, outer_rule, tanh_sinh


def assemble(X, n_x, n_t, n_c, n_b, workers, verbose):
    """T = sum over the nodes (a, b) of p of phi(p)[s] M_ab[i, r]. A job is one radial node a and a batch of nodes b of mu_p; it returns
    the slices (phi, M), at most ~64 MB. Only this process holds the N^3 tensor: memory ~ N^3 + workers (process + batch), not
    workers N^3. The default number of workers is capped so that this stays below half the machine's memory."""
    rules, N = (n_x, n_t, n_c, n_b), X.n * X.L
    T = np.zeros((N, N, N))
    batch = int(max(1, min(n_t, 64e6 // (8 * N * N))))
    jobs = [(X, a, rules, range(b, min(b + batch, n_t))) for a in range(n_x) for b in range(0, n_t, batch)]

    def add(part):
        Phi, M = part                                                   # [b, s], [b, i, r]
        for i in range(N):
            T[i] += Phi.T @ M[:, i, :]

    workers = workers or default_workers(N, batch)
    if workers == 1:
        for job in jobs:
            add(_node(job))
        return T
    threads = os.environ.get('VECLIB_MAXIMUM_THREADS'); os.environ['VECLIB_MAXIMUM_THREADS'] = '1'   # one BLAS thread per process
    try:
        with ProcessPoolExecutor(workers, mp_context=get_context('spawn')) as pool:
            for j, part in enumerate(pool.map(_node, jobs)):
                add(part); del part
                if verbose:
                    print(f'  job {j + 1}/{len(jobs)} ({workers} workers)', end='\r', flush=True)
    finally:
        if threads is None:
            os.environ.pop('VECLIB_MAXIMUM_THREADS')
        else:
            os.environ['VECLIB_MAXIMUM_THREADS'] = threads
    return T


def node(Xp, Xq, a, rules, bs=None):
    """The contribution of the radial node a of p, and of the nodes bs of mu_p (default all), to the two halves Jp, Jq of juttner/layers.parts, with
    the basis Xp at p and Xq at q (the same one, or those of two species), as slices, one per node b: phi(p)[s] (with the weights of p),
    and [i, r] for Jp and for Jq."""
    n_x, n_t, n_c, n_b = rules; n, L = Xp.n, Xp.L; N = n * L
    xp, rp, wp = outer_rule(Xp.energy, Xp.Z, n_x)
    _, rq, wq = (v[0] for v in inner_rule(Xq.energy, Xq.Z, xp[a:a + 1] * (Xp.theta / Xq.theta), n_x))
    mp, wm = roots_legendre(n_t)
    s, ws = tanh_sinh(n_c); beta = 2 * np.pi * np.arange(n_b) / n_b
    sn = np.sqrt(s * (2 - s))
    cb, sb = np.cos(beta), np.sin(beta)
    bs = range(n_t) if bs is None else bs
    Phi, Jp, Jq = np.empty((len(bs), N)), np.empty((len(bs), N, N)), np.empty((len(bs), N, N))
    radp = Xp.radial(rp[a:a + 1]); A, B, C, xr = Xq.radial(rq); Bt = B - A * xr                      # [l, k, rq]
    for j, b in enumerate(bs):
        st = np.sqrt(1 - mp[b]**2)
        ep, e1, e2 = np.array([st, 0, mp[b]]), np.array([mp[b], 0, -st]), np.array([0, 1., 0])
        # e_q and e_p - e_q on the angular nodes [c, beta, 3]
        side = sn[:, None, None] * (cb[:, None] * e1 + sb[:, None] * e2)[None]
        eq = (1 - s)[:, None, None] * ep + side
        dpq = s[:, None, None] * ep - side
        eq, dpq = eq.reshape(-1, 3), dpq.reshape(-1, 3)
        wang = (ws[:, None] * np.full(n_b, 2 * np.pi / n_b)).ravel()
        phi_p, Gr_p, Gz_p, _ = (v[0, 0] for v in Xp.basis(radp, np.array([mp[b]])))
        grad_p = Gr_p[None] * ep[:, None] + Gz_p[None] * np.array([0, 0, 1.])[:, None]          # [3, N]
        # kernel on [rq, ang]
        y = (rp[a] - rq)[:, None, None] * ep + rq[:, None, None] * dpq[None]                     # p - q, [rq, ang, 3]
        rho, rho_tau, lam = kernel_scalars(rp[a], rq[:, None], np.repeat(s, n_b)[None])
        P = rp[a] * ep; Qv = rq[:, None, None] * eq[None]                                          # p and q, [rq, ang, 3]
        wt = lam * wq[:, None] * wang[None]
        # Phi e_q and Phi e_z, [rq, ang, 3]: Phi u = Lambda [rho tau u - y (y.u) + rho (p (q.u) + q (p.u))]
        pe = (P @ eq.T)[None]                                                                      # p.e_q
        Pq = rho_tau[..., None] * eq[None] - y * (pe - rq[:, None])[..., None] \
            + rho[..., None] * (P * rq[:, None, None] + Qv * pe[..., None])
        Pz = rho_tau[..., None] * np.array([0, 0, 1.]) - y * y[..., 2:3] \
            + rho[..., None] * (P * Qv[..., 2:3] + Qv * P[2])
        Pq *= wt[..., None]; Pz *= wt[..., None]
        kernel = {(0, 0): (eq[None] * Pq).sum(-1), (0, 1): (eq[None] * Pz).sum(-1), (1, 0): Pq[..., 2], (1, 1): Pz[..., 2]}
        # basis functions are radial x angular: test gradient (Gr, Gz) = (B Y + C E, C D), trial (Gt, Gz) = (Bt Y + C E, C D),
        # on e_q and e_z. Sum over the angles first, for each pair of degrees (cost ~ L^2), then over the radii (cost ~ N^2).
        Y, Dd = zonal(L, eq[:, 2]); E = np.arange(L)[:, None] * Y - eq[:, 2] * Dd
        test, trial = [(B, Y, 0), (C, E, 0), (C, Dd, 1)], [(Bt, Y, 0), (C, E, 0), (C, Dd, 1)]
        W, V = np.zeros((L, n, L, n)), np.zeros((3, L, n))
        for Ri, Ai, di in test:
            for Rr, Ar, dr in trial:
                K = np.einsum('la,ra,ma->rlm', Ai, kernel[di, dr], Ar, optimize=True)
                W += np.einsum('lkr,mjr,rlm->lkmj', Ri, Rr, K, optimize=True)
        for Rr, Ar, dr in trial:
            S = np.einsum('rac,ma->rcm', Pz if dr else Pq, Ar, optimize=True)
            V += np.einsum('mjr,rcm->cmj', Rr, S, optimize=True)
        W = W.transpose(1, 0, 3, 2).reshape(N, N); V = V.transpose(0, 2, 1).reshape(3, N)          # flat index k L + l
        Phi[j], Jp[j], Jq[j] = 2 * np.pi * wm[b] * wp[a] * phi_p, grad_p.T @ V, W
    return Phi, Jp, Jq


def _node(job):
    X, a, rules, bs = job; Phi, Jp, Jq = node(X, X, a, rules, bs)
    Jp -= Jq; return Phi, Jp


def default_workers(N, batch, process=0.7e9):
    """All cores, but no more than half the physical memory: the N^3 tensor here, and per worker its process (~0.5-0.7 GB measured)
    and a batch of slices in flight (twice: built and pickled)."""
    try:
        memory = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')
    except (ValueError, OSError, AttributeError):
        return os.cpu_count()
    room = memory / 2 - 1.2 * 8 * N**3
    return int(max(1, min(os.cpu_count(), room // (process + 2 * 8 * batch * (N * N + N)))))


def brute(Xp, Xq, n_x=None, n_t=None, n_c=121, n_b=None):
    """(Jp, Jq) as juttner/species.halves, for two different bases. p is always outside, q split at the kink; one process, small sizes."""
    n, L = Xp.n, Xp.L; N = n * L; n_x = n_x or 2 * n + 40
    rules = n_x, n_t or 2 * L + 6, n_c, n_b or 2 * L + 10; out = np.zeros((2, N, N, N))
    for a in range(n_x):
        Phi, *J = node(Xp, Xq, a, rules)
        for T, M in zip(out, J):
            T += np.einsum('bs,bir->isr', Phi, M, optimize=True)
    return out
