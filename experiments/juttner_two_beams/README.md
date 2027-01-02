# Two beams: a published test, against Daniel, Taitano and Chacón

> **Status:** 2026-12-30, exploratory. The original solver (`juttner/axisym.py`), no cut. 2027-01-01: the faster beams of their Fig. 6 added (last section). Before a paper: confirm their density convention and derive the time conversion in general (below).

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
- **Theirs are read off a figure**, absolute errors divided by our |f|, and measured against their own 1024 × 512 grid. If their density is 1 per beam, their errors are about 40% smaller;
  the colour bars of their Fig. 6 point to total density 1, as here (last section). Not stated in the paper.
- **Time:** our t = theirs / 2, from the critical field (1 in their units, 2 in ours). Also derived for a cold background at rest: their eqs. 4 and 8 with f = δ give the drag 1/v², ours is 2/v²;
  and their ion term (eq. 9) is half of ours. Not derived for a general f.

![errors](two_beams.png)

**The relaxation** (24 × 20, θ = 0.25). The relative entropy decreases at every output time (negative values of f set to 0), and the distance to the exact Jüttner is 2e-9 at t = 20. The patches at t = 0, ~1e-5, are truncation error.

![plane](relax_plane.png)
![curves](relax_curves.png)

**The choice of θ.** At θ = 0.2 the solution comes close to the exact Jüttner by t = 10, then leaves it: 1e-3 at t = 50 (32 × 24), against 1e-11 at θ = 0.25. The basis does not hold the final Jüttner well enough. The error at t = 50
follows ((θ_eq - θ)/θ)^n (a guess that fits n = 20, 24, 32 at both θ; not derived). No growing mode at l = 0 (`stab.py`); l > 0 not checked. So θ must suit the end state too: the best fit at t = 0 (θ = 0.2) is not the best later.

## The faster beams of their Fig. 6 (2027-01-01)

p = ±2, θ_b = 0.15, until their t = 550 (ours 275); the exact end state has θ_eq = 0.8971. Basis: θ = 0.6, 64 × 24, of which 768 functions are even (`fig6_run.py` builds only those). Log: `fig6.log`.

![fig6](fig6.png)

- **End:** the exact Jüttner to 7e-13 (relative L²), and to 3e-12 pointwise where f > 1e-8. 48 × 24 gives the same. No drift of mass or energy seen; theirs, read off their Fig. 6b, are about 1e-9 and 1e-8.
- **Start:** error 7.5e-3 (48 × 24: 2e-2).
- **The background is not clean on their scale** (`fig6_full.png`, down to 1e-10): rays above the beams, up to 2e-4 of the peak, where f should be < 1e-10, and f < 0 between them (≥ -8e-4 of the peak). They are the truncation error of two
  narrow beams in global functions. They fall in time (f ≥ -5e-7 of the peak at our t = 0.5) and are gone at the end. More degrees than 24 hardly help, and the radial part helps slowly: 64 × 32 at θ = 0.5 still has 9e-5.
  So `fig6.png` shows three decades below the peak; say so in a caption. Their grid, with a scheme that keeps f ≥ 0, does not have this.
- **θ is a compromise:** f/√w ∈ L² at the start needs θ > 0.318, and the end state is held only if (θ_eq - θ)/θ is well below 1 (0.50 here, 0.79 at θ = 0.5).
- **Their density:** the tops of their colour bars, measured on the image, are log₁₀ f ≈ -0.87 (start) and -1.73 (end). The exact peaks are -0.73 and -1.63 for total density 1, and -0.42 and -1.33 for 1 per beam. So total 1, most likely.

```
python3 fit.py                                  # projection errors, to choose theta and the sizes, ~10 s
python3 run.py theta n L [n L ...]              # -> r_theta_n_L.npz (not committed, 63 MB in all); sizes and times in run.log; 32 24: ~1-2 min, ~4 GB
python3 cmp.py                                  # needs all the runs of run.log -> two_beams.png, cmp.log
python3 stab.py                                 # -> stab.log
python3 relax_run.py; python3 relax_fig.py      # ~25 s -> relax.npz, relax_plane.png, relax_curves.png
python3 fig6_run.py check; python3 fig6_run.py 64 24 .6     # seconds; ~3 min with 4 threads (48 24: the same) -> fig6_64_24_0.6.npz (committed)
python3 fig6_fig.py                                         # ~30 s -> fig6.png, fig6_full.png; the output of both in fig6.log
```
