# Four Jüttner blobs: general 3D data (all l, m)

> **Status:** exploratory, 2026-12-20 and 21. General 3D data, up to 32³ functions; `unequal` not run at full size. Paper: appendix. The paper regenerates what it uses with its own scripts.

The nonlinear relativistic Landau equation for data with **no symmetry axis**, in the Jüttner basis (`juttner/full.py`). Units m = c = 1.
The previous experiment (`../juttner_beams/`) did axisymmetric data (m = 0); this one does every m.

**The operator.** `juttner/full.py` stores the operator through its rotational factorisation,
Q[(k_i,l_i,m_i), (k_s,l_s,m_s), (k_r,l_r,m_r)] = A[l_i,l_s,l_r][k_i,k_s,k_r] · G[(l_i,m_i), (l_s,m_s), (l_r,m_r)],
G the integral of three real spherical harmonics (the Coulomb paper, Sec. 2.4 "Rotations: what has to be stored"; Hanke and Torrilhon
2023, eqs. 33 and 35). A is the m = 0 tensor of `juttner/axisym.py` divided by G at m = 0, so **the full 3D operator costs one
axisymmetric quadrature**. Storage, product and linear part follow the Coulomb code (`coulomb_landau/landau/full.py`), copied, not
imported. Coefficients f[k, l² + l + m]. Invariants: 1, γ and (p_x, p_y, p_z) are test functions, so mass, momentum and energy are
conserved exactly.

**Initial data.** f₀ = Σ_j a_j J(U_j, θ_b): four Jüttners at temperature θ_b, drifting with four-velocity u towards the corners
(1,1,1), (1,−1,−1), (−1,1,−1), (−1,−1,1)/√3 of a tetrahedron (a relativistic version of the four blobs of Pennie and Gamba 2019, as in
the Coulomb paper). The end state is the Jüttner with the mass, momentum and energy of f₀ (closed form, Bessel functions). The basis is
centred on it (θ = θ_eq); time stepping ETDRK4 (`scheme='etd'`), t ∈ [0, 100].

```
python3 run.py equal     # ~3 min on 10 cores  -> equal.npz, equal.png
python3 run.py sharp     # ~21 min             -> sharp.npz, sharp.png
python3 run.py sharp_large   # ~35 min, one process, ~3 GB at the end (2026-12-21, new builder) -> sharp_large.npz, .png, .log
python3 run.py unequal   # not run yet: weights 0.4, 0.3, 0.2, 0.1, momentum in an oblique direction, drifting end state
python3 run.py <case> replot   # the figures again from <case>.npz
python3 checks.py        # the operator checks below, ~1 min
```

## Results

| case | blobs (u, θ_b) | sizes K+1 = L+1 | f₀ resolved to | moments, error / change over the run | H[f \| J_eq] | distance to end state at t = 100 | negative mass |
|---|---|---|---|---|---|---|---|
| `equal` | 0.8, 0.4 (one merged peak) | 10 (1000), 12 (1728) | 1e-2, 5e-3 | ≤ 1e-14 / 0 | 0.16 → 1e-29, no rises | 1.2e-14 | ≤ 1e-5 |
| `sharp` | 1.2, 0.25 (four visible peaks) | 16 (4096), 20 (8000) | 5e-2, 3e-2 | ≤ 2e-14 / 0 | 0.62 → 2e-29, no rises | 3e-14 | ≤ 2e-3 |
| `sharp_large` | 1.2, 0.25 (the same) | 24 (13824), 28 (21952), 32 (32768) | 1e-2, 7e-3, 4e-3 | ≤ 2e-14 / 0 | 0.61–0.65 → 1e-29, no rises | 2e-14, 4e-14, 3e-14 | ≤ 1e-3, 4e-4, 1e-4 |

θ_eq = 0.682 (`equal`), 0.685 (`sharp`); all four weights 1/4, so no momentum and the end state is the basis weight. Between the two
sizes f differs by at most 1e-2 (`equal`) and 4e-2 (`sharp`). Cost of the larger size: operator 77 s / 678 s, run 8 s / 95 s.

- **`equal.png`** is the accurate run. Its blobs are broad (width ≈ 0.7, centres ±0.46 in (p_x, p_y)), so integrated over p_z they
  merge into one peak with square contours; row (b), the part that depends on direction (l > 0), shows the anisotropy, which decays
  from 8e-3 to 5e-12 by t = 30.
- **`sharp.png`** is the picture (`sharp_short.png`: the same without row (b), the one shared): four separate peaks that become round by t ≈ 2. Resolved only to 3e-2 (the two sizes differ by
  4e-2): right qualitatively, not to many digits. Sharper blobs are the hard case for this basis (all functions are centred on one
  Jüttner at θ_eq): u = 1.5, θ_b = 0.2 is resolved only to 1e-1 at K+1 = L+1 = 20 and 8e-2 at 24.

- **`sharp_large.png`** (2026-12-21): the `sharp` data at 24³, 28³ and 32³ functions, possible since the operator is built by
  `juttner/layers.py` and only the stored blocks are formed (`experiments/juttner_builder/`). Between consecutive sizes f differs by at
  most 1e-2 (24 → 28) and 6e-3 (28 → 32), relative in L²(1/w) over the whole run: the picture is now right to well under 1e-2, against
  3e-2 before. Convergence is steady but slow, as expected for blobs this sharp; the entropy curves of 28³ and 32³ coincide. Cost of
  32³: operator 332 s, run 656 s (one process); the figures took ~18 min with the old plotting, now ~12 times faster (`full.py`:
  `ratio_at` sums over m before k, and `harmonics` uses the recurrence of the associated Legendre functions instead of `lpmv`).

f₀ resolved to (relative error of the projection) for other blobs, θ = θ_eq:

| u, θ_b | 12 | 16 | 20 | 24 |
|---|---|---|---|---|
| 0.8, 0.4 | 5e-3 | 1e-3 | 2e-4 | 6e-5 |
| 1.2, 0.25 | 1e-1 | 5e-2 | 3e-2 | 1e-2 |
| 1.5, 0.2 | 3e-1 | 2e-1 | 1e-1 | 8e-2 |

## Checks of the operator (`checks.py`)

- K+1 = 6, L+1 = 5: the m = 0 block equals the axisymmetric operator to 1e-15 (relative); m = 0 data give exactly 0 at m ≠ 0;
  Q(w, w) = 3e-14; the rows of the invariants are 0 (3e-16 before being set to 0); a Jüttner drifting with U = (0.3, −0.2, 0.25)
  has mass, momentum and energy equal to the closed form to 1e-14.
- Rotation, K+1 = L+1 = 10: two beams along x evolved in 3D (all m) against the same beams along z evolved with the axisymmetric
  operator, rotated: 3e-13 at t = 0 to 3e-10 at t = 30 (relative). This needs enough angles in the projection onto the harmonics:
  `Grid` uses 4L + 24 (with 2L + 16 the difference was 1e-6, aliasing).

## Notes

- Memory: the plotting grid of `full.Grid` uses its own 160-node radial rule (the quadrature rule of the operator is much larger),
  and the entropy is computed one time at a time; without that the run at 1728 functions took several GB.
- We have not found a run of the nonlinear relativistic Landau equation for data with no symmetry axis. A solver on a 3D momentum grid
  exists (Shiroto and Sentoku 2019); its test, two beams, has an axis. NORSE and Daniel, Taitano and Chacón use two momentum coordinates.
  Literature: `../../docs/literature.md`.
