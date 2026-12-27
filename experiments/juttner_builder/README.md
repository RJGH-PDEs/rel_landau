# A fast builder for the m = 0 tensor (`juttner/layers.py`)

> **Status:** exploratory, 2026-12-21. The fast builder agrees with the all-angles quadrature to ~1e-14. Paper: main text (quadrature check and cost). The paper regenerates what it uses with its own scripts.

> **Update, 2026-12-26:** the times below are those of 2026-12-21. `juttner/layers.py` now sums over the inner radius first, and 768 functions take ~20 s
> (`experiments/juttner_table/README.md`).

**Answer:** the angular integrals of the relativistic Landau tensor reduce to 1D integrals, as in the Coulomb paper. The tensor is the
same to ~1e-14, and the build is 20–50 times faster: N = (K+1)(L+1) = 768 now takes 3.5 min in one process (before: about an hour on
10 cores, and it ran a 16 GB laptop out of memory).

## The idea

`juttner/axisym.py` used to integrate over the directions of p and q at every radial pair, for every pair of degrees: cost ~ L^4 per
radial pair. For fixed |p| and |q| the map

    sigma(e') -> L[sigma](e) = int_S Phi(|p| e, |q| e') sigma(e') de'

commutes with rotations (Phi(Rp, Rq) = R Phi(p, q) R^T), so it maps the vector spherical harmonics of degree nu to themselves:

    L[V_nu] = vV V_nu + vW W_nu,   L[W_nu] = wV V_nu + wW W_nu,   L[X_nu] = xX X_nu,
    V = grad_S Y - (nu+1) Y e,   W = grad_S Y + nu Y e,   X = e x grad_S Y.

(X has the other parity and Phi(-p, -q) = Phi(p, q), so X does not mix with V, W.) The five coefficients are computed at the north pole,
on m = 0 fields (radial part) and m = 1 fields (tangential part): one integral in s = 1 - cos(angle) (tanh-sinh, the same rule as
before, for the singularity at p = q) and an azimuth rule that is exact. The rest is the assembly of the Coulomb paper
(`coulomb_landau/paper`, appendix "The formulas of the quadrature"; code `coulomb_landau/landau/full.py`, ported, not imported):
J_p in closed form with the Gaunt integrals, J_q through the coefficients of d_j phi_i F_r on the vector harmonics, then the radial sums.

**One difference from Coulomb:** for the Coulomb kernel xX = 0, so the Coulomb code has no X. Here xX ≠ 0, and X enters J_q through the
x component (the field d_x phi_i F_r has a part on the X built from sin(phi) harmonics). Without it the blocks with l_s, l_r ≥ 1 are wrong.

## Checks (`python3 check.py`, ~1 min; `check.py big` adds N = 432, 768)

| size | quadrature (6 workers) | layers | difference / max entry | invariant rows before zeroing (quadrature / layers) |
|---|---|---|---|---|
| K+1 = 6, L = 5, θ = 0.5 | 3.4 s | 0.18 s | 3.7e-15 | 2e-16 / 8e-16 |
| K+1 = 8, L = 6, θ = 1 | 4.9 s | 0.25 s | 7.1e-15 | 3e-16 / 6e-16 |
| K+1 = 10, L = 8, θ = 0.3 | 8.2 s | 0.50 s | 9.0e-15 | 4e-16 / 2e-16 |
| K+1 = 12, L = 10, θ = 0.8 | 57 s | 1.2 s | 7.9e-15 | 5e-16 / 5e-16 |
| K+1 = 14, L = 16 (N = 224) | 315 s | 6.3 s | 1.4e-14 | |

The layer coefficients themselves were checked against brute-force 2D integrals of L[V_3] and L[W_3] at a general point (agreement to
all printed digits). `experiments/juttner_blobs/checks.py` (3D: m = 0 against axisymmetric, Q(w, w), conservation, rotation) gives the
same numbers as with the old builder, in 11 s instead of 54 s.

## Cost (layers, one process, under `nice`)

| N = (K+1)(L+1) | time | peak memory |
|---|---|---|
| 224 (14, 16) | 6.3 s | 0.7 GB |
| 432 (18, 24) | 35 s | 1.4 GB |
| 768 (24, 32) | 3.5 min | 4.2 GB |

The layer coefficients take 0.3 s at N = 432; the rest is the radial sums over the triples of degrees (dense N^3 tensor). Grouping them
into larger matrix products could give a few times more. The memory is the tensor itself (8 N^3 bytes) plus the plotting grid.

`AxisymOperator(..., builder='quadrature')` keeps the old builder (parallel; its memory was fixed in e39ead5).

## 3D: the blocks only (`FullOperator`, default)

`juttner/full.py` stores A[l_i, l_s, l_r] only for the allowed triples with l_s >= l_r, times the sparse Gaunt table (Coulomb code). It
used to cut them out of the dense m = 0 tensor, about 8 times larger. Now `layers.assemble(..., blocks=True)` computes those blocks
alone (`AxisymOperator(..., dense=False)`, which `FullOperator` uses): same blocks, bit for bit (checked at K+1 = L+1 = 6 and 10), and
`experiments/juttner_blobs/checks.py` unchanged. Measured (one process, under `nice`), with random data for one evaluation:

| K+1 = L+1 | 3D functions | build | blocks | peak process | one Q(f, f) |
|---|---|---|---|---|---|
| 20 | 8,000 | 24 s | 0.07 GB | 0.4 GB | 0.04 s |
| 24 | 13,824 | 63 s | 0.20 GB | 0.9 GB | 0.07 s |
| 28 | 21,952 | 157 s | 0.50 GB | 1.7 GB | 0.17 s |
| 32 | 32,768 | 336 s | 1.10 GB | 2.4 GB | 0.28 s |

The build grows like n^5.5 (the radial sums over the triples); 40^3 = 64,000 functions would be ~20 min and ~5–6 GB (not run).
Before this, 20^3 took 11 min to build and the dense tensor capped 3D runs near 28^3.
