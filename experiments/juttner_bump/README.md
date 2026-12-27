# Bump on tail: the limits of a basis centred on one Jüttner

> **Status:** exploratory, 2026-12-21. The limits of the basis for fast beams; no relaxation results saved. Paper: appendix (limitations). The paper regenerates what it uses with its own scripts.

A Jüttner bulk at rest (90% of the mass, θ = 0.5) and a beam along +z (10%, four-velocity u_b, θ_b = 0.2), axisymmetric. The run is
that of `../juttner_beams/run.py` with other data; the basis is the Jüttner at rest at the equilibrium temperature θ_eq.

**No relaxation results are saved here.** The first full run (2026-12-21, sizes up to 768 functions, with the old quadrature builder)
froze the laptop. With the present builder (`juttner/layers.py`) 768 functions took ~3.5 min and ~4 GB for the tensor alone (since 2026-12-26 ~20 s; the dense tensor is still 3.6 GB).

**What it showed.** How well f₀ is resolved (relative error of its projection, L²(1/w); recomputed on 2026-12-22, basis only):

| u_b | θ_eq | (U₀ + U) θ_b / 2 | K+1, L = 14, 16 | 18, 24 | 24, 32 | |
|---|---|---|---|---|---|---|
| 1 | 0.498 | 0.24 | 9e-3 | 4e-3 | 1e-3 | resolved |
| 2 | 0.546 | 0.42 | 2e-1 | 6e-2 | 2e-2 | marginal |
| 4 | 0.641 | 0.81 | 1 | 1 | 1 | not in the space |

A Jüttner at θ_b drifting with four-velocity U (U₀ = √(1 + U²)) is in the weighted space, f/√w ∈ L², only if the basis temperature is
above (U₀ + U) θ_b / 2. For u_b = 4 it is not, so no number of functions helps. The criterion is to be derived in the audit
(`paper/audit.md`, session 2).

```
python3 run.py u1     # or u2; sizes (14, 16), (18, 24), (24, 32): minutes, ~4 GB -> <case>.npz, <case>_2d.png, <case>_relaxation.png
```
