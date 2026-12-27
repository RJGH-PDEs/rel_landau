# The table of the five numbers against `juttner/layers.py`

> **Status:** exploratory, 2026-12-26. The table gives the same tensor as `layers.layer` to rounding. Nothing in `juttner/` uses it.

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
