# The table of the five numbers against `juttner/layers.py`

> **Status:** exploratory, 2026-12-26. The table gives the same tensor as `layers.layer` to rounding, and `clear.py` builds the tensor from it, faster. Nothing in `juttner/` uses them.

`table.py` computes the coefficients of the kernel on the vector spherical harmonics with the explicit 1D integrals of Theorem "The five
numbers" (`docs/notes/quadrature_lesson/lesson.tex`). `layers.layer` instead puts e at the pole and sums over 8 azimuths. `table.layer` has
the same arguments and results, so `compare.py` can put it in place of `layers.layer`, in memory only, and rebuild everything else.

`python3 experiments/juttner_table/compare.py` (~40 s, at most 4 processes):

| Compared | Largest relative difference |
|---|---|
| Coefficients, relative to the largest at each radial pair (θ = 0.1, 1, 10; L = 8, 32) | 1e-14 |
| m = 0 tensor (θ = 0.1, 1, 10 with n = L = 8; θ = 1 with n = 6, L = 16) | 2e-15 |
| Tensor from the table against the quadrature in all the angles (n = L = 4) | 6e-15 |
| Golden outputs of `tests/` that call `layer` (axisymmetric, 3D, mixture), recomputed with the table | 7e-14 (bound 1e-13) |

- For r_q ≪ r_p and high degree the coefficients are tiny, and there the two differ in relative terms by up to order 1. It is rounding, and
  it does not reach the tensor.
- The coefficients alone take 0.03 s instead of 0.44 s (θ = 1, n = L = 8, one process).
- Both use the same nodes in s, `kernel_scalars` and radial rule. This compares the two formulas, not the accuracy of those (`paper/audit.md`).

`python3 experiments/juttner_table/assembly.py` (~20 s, one process) assembles the tensor as the note writes it (Step 1: J^p, J^q, the radial and
gradient parts, only the degrees l_s ± 1 and l_s in J^q). Against `layers.py`, for θ = 0.1, 1, 10 and n = L up to 6, J^p, J^q and Q differ by at
most 8e-15, and Q differs from the quadrature in all the angles by 8e-15 (n = L = 4, θ = 1).

## A faster build (`clear.py`)

`clear.py` builds the m = 0 tensor for one basis as the note describes it. `python3 experiments/juttner_table/speed.py check` compares it with
`layers.py` (1e-14 or less), with the quadrature in all the angles (3e-15) and with the golden outputs `axisym_layers` and `full` (within their bound).
`speed.py time` times a sample of blocks, one process, one BLAS thread, θ = 1 (2026-12-26). Totals are setup + blocks × time, without storing T:

| n × L | `layers.py` | clear, all degrees in J^q | clear |
|---|---|---|---|
| 16 × 16 (256) | 17 s | 1.6 s | 1.2 s |
| 24 × 32 (768) | 444 s | 30 s | 17 s |

- Most of the gain comes from the order of the radial sums. For each r_p the integral over r_q is done before the factor ψ_s(r_p) is applied.
  `layers.py` kept all the pairs (r_p, r_q) until the last product.
- Keeping only the degrees l_s ± 1 and l_s in J^q saves a further factor of up to 1.8. With the old order of the sums it saved nothing measurable.

**Now in the solver (2026-12-26).** `juttner/layers.py` has since taken both changes, in its own basis V, W, X and also for two species. The table
above is against the version before (commit 34dc88f); `speed.py` run today compares with the new one. New `layers.py`: 256 functions in 2.2 s
(before: 16 s), 768 in 19 to 24 s (before: 444 s, extrapolated).
