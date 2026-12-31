# Two beams: a published test, against Daniel, Taitano and Chacón

> **Status:** 2026-12-30, exploratory. The original solver (`juttner/axisym.py`), no cut. Two points to settle before a paper: their density convention and the time conversion (below).

Two Jüttners at θ_b = 0.1 with p = ±1 along one axis, total density 1, relax to the Jüttner at θ_eq = 0.3629. This is the convergence test of D. Daniel, W. T. Taitano, L. Chacón, CPC 254 (2020) 107361,
arXiv:1902.10241, sec. 5.2.2 and Fig. 12a (finite differences, 2nd order, uniform grid, p up to 15). Axisymmetric; by the mirror symmetry only even l are nonzero, and only those are evolved.
Unknowns are counted as n × L, odd l included.

**Error at their t = 0.15** (our 0.075), relative L²:

| | unknowns | error |
|---|---|---|
| theirs | 8192, 32768, 131072 | 3e-2, 9e-3, 2e-3 |
| ours, θ = 0.2: 12 × 12, 16 × 16, 24 × 20 | 144, 256, 480 | 1e-3, 1e-4, 2e-5 |

- Our reference is 32 × 24 at θ = 0.2; the one at θ = 0.25 agrees to 1e-5 at that time. Mass and energy: no drift seen.
- **Not a speed comparison:** our unknowns are all coupled (dense tensor). Their scheme keeps f ≥ 0; ours does not (12 × 12: -2e-4 of the maximum at that time).
- **Theirs are read off a figure**, absolute errors divided by our |f|, and measured against their own 1024 × 512 grid. If their density is 1 per beam, their errors are about 40% smaller.
- **Time:** our t = theirs / 2, inferred from the critical field (1 in their units, 2 in ours). Not derived from the two operators yet.

![errors](two_beams.png)

**The relaxation** (24 × 20, θ = 0.25). The relative entropy decreases at every output time (negative values of f set to 0), and the distance to the exact Jüttner is 2e-9 at t = 20. The patches at t = 0, ~1e-5, are truncation error.

![plane](relax_plane.png)
![curves](relax_curves.png)

**The choice of θ.** At θ = 0.2 the solution comes close to the exact Jüttner by t = 10, then leaves it: 1e-3 at t = 50 (32 × 24), against 1e-11 at θ = 0.25. The basis does not hold the final Jüttner well enough. The error at t = 50
follows ((θ_eq - θ)/θ)^n (a guess that fits n = 20, 24, 32 at both θ; not derived). No growing mode at l = 0 (`stab.py`); l > 0 not checked. So θ must suit the end state too: the best fit at t = 0 (θ = 0.2) is not the best later.

```
python3 fit.py                                  # projection errors, to choose theta and the sizes, ~10 s
python3 run.py theta n L [n L ...]              # -> r_theta_n_L.npz (not committed, 63 MB in all); sizes and times in run.log; 32 24: ~1-2 min, ~4 GB
python3 cmp.py                                  # needs all the runs of run.log -> two_beams.png, cmp.log
python3 stab.py                                 # -> stab.log
python3 relax_run.py; python3 relax_fig.py      # ~25 s -> relax.npz, relax_plane.png, relax_curves.png
```
