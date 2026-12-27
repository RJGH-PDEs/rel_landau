# CLAUDE.md

Guidance for Claude Code (claude.ai/code) in this repository.

## What this is

Research code: a **Petrov-Galerkin spectral solver for the nonlinear relativistic Landau equation** whose weight is the Jüttner
distribution (package `juttner/`). It is being turned into a publication and a thesis chapter, so every equation and number must be
auditable against the code. The clean-up and audit run over several sessions; the plan is
`~/.claude/plans/swift-launching-unicorn-of-59c41cba-9b09-45f0-8e95-d9f7e56c2242.md` (sessions 1 to 4 done 2026-12-22,
and the first draft of session 5, `paper/main.tex`).

`legacy/` is the earlier Gaussian-weight pipeline, **frozen**: do not develop it or import from it. Its conventions and how to run it are in
`legacy/README.md`.

## Rules

- **Run `python3 tests/run.py` before and after any change to `juttner/`** (~40 s). A refactor must reproduce the golden outputs to 1e-13.
  Rewrite them (`python3 tests/golden.py write [case]`) only when the numbers are meant to change, and explain it in the same commit.
- Move first, then change: pure moves are one commit, logic changes another.
- `juttner/` imports nothing from `legacy/` nor from the sibling repo `coulomb_landau` (code from there is copied, with a comment). The Coulomb
  check reads `experiments/juttner_relaxation/coulomb_rates_n12.csv`.
- Heavy runs: the laptop has 16 GB. Cap the workers, use `nice`, and state time and memory first.
- Scripts in `experiments/` overwrite their committed `.npz` and `.png`. To try something, run a copy elsewhere.

## Layout

- `juttner/`: the solver. `tests/`: `run.py` (runner), `golden.py` (golden outputs, `golden/*.npz`), `checks.py` (structural checks).
- `paper/main.tex`: the reading draft, for Rodrigo alone (no journal): the scheme as it is in the code. Margin notes (`\impl`) name the function and the check
  of each equation, and measured numbers come from data files (`\val`). **After renaming or changing anything in `juttner/`, `tests/` or `paper/audit/`, run
  `python3 paper/check.py`** (instant; `write` rewrites `numbers.tex`), and correct the text if a formula changed. Build: `cd paper && latexmk -pdf main`.
  `paper/experiment.py`: its two-beam run (~2 min, 4 processes).
- `paper/audit.md`: the audit of the mathematics, item by item, with its findings; `paper/audit/run.py` runs its checks (~40 s).
- `experiments/juttner_*`: exploratory runs, each README with a status line. They run from any folder.
  `experiments/juttner_table/`: the quadrature as the note describes it, isolated (`table.py` the five numbers, `clear.py` the tensor), checked against `layers.py`.
- `docs/notes/juttner_note/note.tex`: the method note (method, with a one-page section on the quadrature; no numerical results; `note_long.tex` has the longer proofs; `assembly_detail.tex` is a parked, checked part of the quadrature section).
  The note is shared with Gamba on Overleaf (there `note.tex` is `main.tex`); the master copy is here. `docs/notes/juttner_note/overleaf.sh status|push|pull`:
  after committing a change to the note, `push` sends it when Rodrigo asks; it stops if Overleaf has edits, and then `pull` merges them here. Do not discard a `pull`
  without telling him: the next `push` would overwrite those edits.
  `docs/notes/juttner_species/species.tex`: several species. `docs/history/juttner_proposal.md`: historical.
  `docs/notes/quadrature_roadmap.md`: Rodrigo's plan to learn the quadrature, piece by piece, from the scratch note (`quadrature_lesson/lesson.tex`) to the little note, with checkboxes.
  `docs/notes/unified_limits.md`: parked idea for the thesis (θ → 0 is Coulomb Landau, θ → ∞ massless Landau).

## The solver

Units m = c = 1; θ = kT/mc²; time as the operator is written (`units.py`: in seconds). Docstrings cite equations by LaTeX label; the key is in
`juttner/__init__.py`, with the table paper symbol → code name. Each formula lives in one function: do not copy it into another module.
Weight w = exp(-x)/Z, x = (γ-1)/θ, a probability density.
- **Basis:** test φ_{k,l,m} = c_l P_k^(l)(x) |p|^l Ŷ_{l,m}, trial ψ = w φ; P_k^(l) orthonormal for |p|^{2l} w d³p, built by Lanczos from a
  Gauss-Laguerre rule. The mass matrix is the identity. 1, γ and **p** are test functions: exact conservation with the true kernel.
- **Sizes:** `n` = K+1 radial functions, `L` = number of degrees (l < L).
- **Tensor index order** [i, s, r] = [test, f(p), ∇f(q)].

| Module | Coefficients | Notes |
|---|---|---|
| `harmonics.py` | | Legendre, real harmonics, selection rules (`triples`), Gaunt table |
| `round.py` | f[k, 0] | l = 0; `kind='coulomb'` gives the non-relativistic operator; also the kernel (`kernel_scalars`), `Energy`, Lanczos and the quadrature rules (`outer_rule`, `inner_rule`) |
| `axisym.py` | f[k, l] | m = 0; `builder='layers'` (default) or `'quadrature'` (`check.py`) |
| `layers.py` | | builds the m = 0 tensor with vector spherical harmonics; the X_ν fields enter, unlike for Coulomb |
| `check.py` | | the same tensors by a quadrature in all the angles, for one basis or two (`brute`). It checks the angular reduction only: the radial rule, the s nodes and the kernel scalars are shared with `layers.py`, and `paper/audit` checks those |
| `full.py` | f[k, l² + l + m] | A (m = 0 blocks) times Gaunt G; stores only blocks with l_s ≥ l_r |
| `species.py` | F[a, k L + l] | `Mixture`; axisymmetric; θ_a = T/μ_a, K_ab = Z_a² Z_b²/μ_a, weights 1/μ on the two terms |
| `evolve.py` | | `steps` is the only stepper (also for `Mixture`); `evolve` returns g = f - w, not f |
| `diagnostics.py` | | entropy, and `Grid`, the base of the grids of the operators |

- Use `scheme='etd'` when the end state is not w (drift, other temperature): the default Lawson stepper does not keep fixed points.
- `builder='quadrature'` with several workers spawns processes: scripts need an `if __name__ == '__main__':` guard.
- Cost of the tensor, one process, one BLAS thread, default n_x (2026-12-26, inner radius summed first): N = (K+1) L = 24 × 32 = 768 in ~20 s and ~2 GB as
  the blocks that `full.py` stores (before: ~7 min); the dense m = 0 tensor adds N³ × 8 bytes, 3.6 GB. 3D at 32³ functions: not measured again.
- Known limits: r^(2l) overflows, largest L = 65, 46, 36 at θ = 0.1, 1, 10; the default n_x = 2n + 40 (n + 36 until 2026-12-22) is too few for θ ≫ 1
  (`paper/audit.md`, F1), and n_c = 121 is checked up to L = 32 only (F9); data must satisfy f/√w ∈ L² (`experiments/juttner_bump/README.md`); very cold runs with
  several species drift by ~5e-10 (stiff rounding).

## References (read-only)

- The original write-up (general weighted scheme, kernel, sparsity): `/Users/rjgh/Documents/Research/Latex/Relativistic Landau/main.tex`, a
  separate git repository. Cite it, never modify it.
- The Coulomb paper and code: the sibling repo `coulomb_landau` (`paper/`, `docs/details/literature.md`). Rotations, storage, quadrature and
  time stepping are explained there: read it before deriving something again.
