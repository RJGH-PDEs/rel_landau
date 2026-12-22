# The earlier pipeline (frozen)

The first code of this project (2025 to July 2026): a Petrov-Galerkin spectral method for the Landau operator with the **Gaussian weight**
exp(-r²/2), radial Laguerre polynomials and real spherical harmonics. Kept as a reference and no longer developed; nothing in `juttner/`,
`tests/` or the new experiments uses it. The solver is now `../juttner/`, whose weight is the relativistic equilibrium.

**The kernel here is simplified:** Λ = 1, i.e. the tensor 𝕊 alone (the write-up's Φ_simple, "Maxwell-molecules-like"), without the scalar
field Λ and its singularity. That was a deliberate choice. `juttner/` uses the full kernel.

## What was verified (July 2026)

`TODO.md` has the part-by-part record. In short: basis, normalisation, mass matrix, gradients, quadrature, kernel tensor, weak form, time
stepping and reconstruction agree with the write-up to 1e-13 or better. Two findings:
- the write-up's Eq. (43) had a misplaced factor 2: μ = √(2·k!/Γ(k+l+3/2)), as in the code;
- the test function (1,0,0) is conserved only in the non-relativistic case; skipping it for relativistic runs was a bug, fixed in eef55db.

The non-relativistic relaxation runs and the Lemou / Villani benchmark (Maxwell molecules, exact solution) are in `experiments/`.

## Where the history is

| Name | What |
|---|---|
| tag `pre-cleanup-2026-12-22` | the whole repository before this folder was made, everything at its original path |
| tag `legacy-2025` | the old `main` (October 2025) |
| branch `classical` | the non-relativistic case and its benchmark |
| branch `relativistic` | the relativistic case with the discrete ("conservative") energy |
| branch `origin/exp_weight` | the start of an exponential weight |

## Running it

Every script runs **from its own folder**: imports are bare and paths relative. The folders keep their positions relative to each other.

```bash
cd legacy/src       && python quadrature.py && python mass_matrix.py   # Gauss-Laguerre x Lebedev rules; mass matrix
cd legacy/src       && python parallel.py                              # the collision tensor (hours: run on a cluster)
cd legacy/src       && python sparse.py                                # list of CSR matrices
cd legacy/time_evol && python time_ev.py                               # forward Euler
cd legacy/plot      && python plot.py                                  # or plot2d.py
cd legacy/src       && python ../pipeline_check.py                     # reduced-order check of the whole chain
```

Needs `numpy scipy sympy matplotlib pylebedev`. The physics (`rel`, `cons`) and n are set in `src/parallel.py`; `cheby/` fits √(1+r²)
by an even polynomial for `cons`. Data folders (`src/{quadrature,mass,results,sparse_operators}`, `plot/{coeff,figures}`,
`time_evol/conservation`) are gitignored. The scripts in `experiments/` were moved from `plot/` and `time_evol/` in July 2026 and still have
relative paths from there: fix them (`../../src`, `../../plot/coeff`) before running.

Conventions, repeated by hand in several files:
- basis function (k, l, m), flat index n²k + l² + l + m, default n = 3;
- `select` = [test function, f(p), ∇g(q)];
- quadrature points [r_p, θ_p, φ_p, r_q, θ_q, φ_q];
- sparsity rules in `src/sparse_rules.py`: `andrea` (in l) and `cai` (in m).

`docs/document.pdf` is a 2004 reference PDF, added with the Lemou benchmark.
