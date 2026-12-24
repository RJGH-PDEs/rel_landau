# One scheme, two limits (parked idea for the thesis)

> **Status:** parked on 2026-12-22, during the audit. Not part of the method paper unless Rodrigo decides so. Nothing here is needed for sessions 3 to 6.

**The story.** Start from the relativistic Landau equation with the Jüttner basis. The temperature θ = kT/mc² is the only parameter, and its two
limits give the two other problems, *basis and collision operator together*:

    Coulomb Landau   <--  θ -> 0  --   relativistic Landau   --  θ -> ∞  -->   massless Landau

The weight is always e^(-energy) and the radial polynomials are always polynomials in the energy. The temperature decides which energy one sees.

| | Cold, θ → 0 | Finite θ | Hot, θ → ∞ |
|---|---|---|---|
| momentum unit | p = √θ v | p | p = θ v |
| energy (γ−1)/θ | v²/2 | x | \|v\| |
| weight | e^(-v²/2) | e^(-x) | e^(-\|v\|) |
| radial polynomials | L_k^(l+1/2)(v²/2) | P_k^(l)(x), by Lanczos | L_k^(2l+2)(\|v\|) |
| kernel | (I − ŷŷᵀ)/\|y\|, y = v − v' | Φ = Λ S | (1 − v̂·v̂') I + v̂v̂'ᵀ + v̂'v̂ᵀ |
| singular at v = v' | yes | yes | no: directions only, bounded |
| size of Q | θ^(-3/2) Q_Coulomb | Q | θ^(-2) Q_massless |
| mass matrix | 1 | 1 | 1 |
| conserved exactly | 1, v, v²/2 | 1, p, γ | 1, v, \|v\| |

**The contribution, as Rodrigo sees it (2026-12-22):** the solver, not the limits of the spaces (those are known, see below). Conservation, equilibrium,
identity mass matrix and rotations are proved once, for general θ, and hold in both limits; only the radial tensor A is computed differently.
Today: Coulomb and relativistic solvers exist; the massless one does not yet (operator on paper, checked for round data).

**A single paper for the three problems (Rodrigo, 2026-12-22, for later):** one scheme, one parameter, three equations. The limits of the basis are cited, not claimed, and the paper is about the
solver. What decides it is the massless operator for l > 0: if it works, this is the paper; if not, the relativistic method stands alone, with the limits as a remark. The massless *Boltzmann*
project shares the hot basis but is another operator, not a limit of this one.

## What is established

| Claim | How | Where |
|---|---|---|
| weight and basis functions, both limits, with constants and signs | proof; numerically for k < 6, l < 4 | `note.tex`, remark "one basis, two limits"; check `basis_limits` |
| kernel, cold | expansion; numerically | audit item 1; `kernel_code` |
| kernel, hot; its null space and sign | by sympy | audit item 12; `massless_kernel` |
| operator, cold: decay rates, round data | 1.9% off at θ = 0.001, linear in θ | `tests/checks.py`, `coulomb` |
| operator, hot: the tensor, round data | 1.4e-3 off at θ = 100 (2e-5 at 1000, not kept in a script) | audit item 12; `massless` |

The checks are in `paper/audit/run.py` unless stated.

## What is not

- The operator for l > 0, in either limit.
- Uniformity: everything is for fixed k and l. In the hot limit the kernel is not uniform for nearly parallel particles (angle ≲ 1/γ).
- Hot runs with the solver need more radial nodes than the default (audit, F1).

## The massless Landau operator in the literature (searched 2026-12-22)

**The kernel is known.** It is the small-angle (Landau) approximation for massless gluons and quarks.

| Reference | What it has | Read |
|---|---|---|
| Mueller, "The Boltzmann equation for gluons at early times after a heavy ion collision", arXiv:hep-ph/9909388 (1999) | eqs. (7), (8): our kernel, no Bose factor, the closest to ours. Says it is that of Lifshitz-Pitaevskii for QED up to a colour factor | sec. 2 |
| Blaizot, Liao, McLerran, "Gluon transport equation in the small angle approximation and the onset of Bose-Einstein condensation", arXiv:1305.2119 (2013) | eq. (6): the same kernel, with Bose statistics f(1+f); f ≪ 1 gives ours. Eqs. (7) to (14): the reduction for isotropic f | up to eq. (14) |
| Lifshitz and Pitaevskii, *Physical Kinetics* | the derivation; both papers above cite it | **not yet** |
| Blaizot, Wu, Yan, arXiv:1402.5049 (2014) | gluons and massless quarks, homogeneous, solved numerically | abstract |
| Gurarie, "Runaway quarks", arXiv:hep-ph/9411231 (1994) | the Landau integral for ultrarelativistic particles, runaways; its B (eq. 8) is written as a projector on the plane normal to p̂ − p̂' | in part |
| Skokov, Smolyansky, Toneev, arXiv:hep-ph/0210099 (2002) | quark-gluon mixtures, Landau approximation, numerical | abstract |

One search found no mathematical analysis (existence, uniqueness, decay) of the massless equation, and we have not seen it presented as the
θ → ∞ end of a discrete scheme. Neither is a claim: search properly first. Journal references are still to be checked.

**The operator needs only a few moments.** Integrating by parts in q, with ∂_{q_j} M_ij = 2 p̂_i/|q|,

    Q(f, f) = ∇·( A ∇f + 2 N₋₁ p̂ f ),   A = (N − p̂·F) I + p̂ Fᵀ + F p̂ᵀ,   N = ∫f,  F = ∫ q̂ f,  N₋₁ = ∫ f/|q|.

For isotropic f, F = 0 and A = N I: eqs. (7), (8) of Blaizot et al. without the Bose factor. The general form was derived by hand here
(2026-12-22) and has no check script yet.

## Has the "one basis, two limits" idea been said before? (first look, 2026-12-22)

| Reference | How close |
|---|---|
| Kuang and Tang, "Globally hyperbolic moment model of arbitrary order for three-dimensional special relativistic Boltzmann equation", arXiv:1705.03990 (2017), sec. 5.3 (read 2026-12-23) | **The closest: both limits of the basis, in one place.** Same structure as ours: polynomials in the energy, times \|p\|^l Y_lm, for the Jüttner weight. Cold (5.3.1): the weight becomes the Maxwellian and the bases "reduce to those in [18]", the non-relativistic ones; no Laguerre formula. Hot (5.3.2, theorem 5.1, with proof): generalised Laguerre in E/θ with parameter 2l+1. Moment model, not a Landau solver. Published, with "with the Anderson-Witting collision" added to the title, in Sci. China Math. 65 (2022) 1029-1064 (Crossref); the section numbers are those of arXiv v1 |
| de Brito and Denicol, arXiv:2401.10098, footnote 5 | orthogonal polynomials for the relativistic equilibrium, "For massless particles, they reduce to the associated Laguerre polynomials" (they cite their ref. [7]). **The hot limit of such a basis is known** |
| Metens and Balescu, Phys. Fluids B 2 (1990) 2076, below eq. (82) | their basis, for the linearised relativistic Landau operator, "in the nonrelativistic limit" becomes "the irreducible tensorial Hermite polynomials". **The cold limit is known** |
| Gabbana, Simeoni, Succi, Tripiccione, "Relativistic lattice Boltzmann methods: theory and applications", arXiv:1909.04502 (abstract, contents) | orthogonal polynomials of the Maxwell-Jüttner weight, "a unified ... procedure ... bridging the gap between the ultra-relativistic regime ... and the non-relativistic one". **The unifying message is known for lattice Boltzmann**: low order, relaxation-time collisions |
| Gabbana, Mendoza, Succi, Tripiccione, "Towards a unified lattice kinetic scheme for relativistic hydrodynamics", arXiv:1703.04605 (abstract) | the same programme, earlier |

**What can be cited, and what cannot.** Kuang and Tang, de Brito and Denicol, and Metens and Balescu orthogonalise with d³p/γ, we with d³p. Cold: γ → 1, the two agree, so the citation is enough. Hot: γ → |p| leaves a factor |v|: their
polynomials tend to L_k^(2l+1)(|v|) and ours to L_k^(2l+2)(|v|): the same space, other functions. (Kuang and Tang prove the index 2l+1; de Brito and Denicol do not print it, but it follows from their measure. Checked numerically
for k = 1, l = 0, 1, 2 at θ = 10⁴, not kept in a script.) So: "known for d³p/γ [refs]; ours follow in the same way", with the short proof of `note.tex`.

Not found so far, for the Landau equation: one Petrov-Galerkin scheme with the full nonlinear operator, exact conservation at every θ, whose basis *and*
collision operator tend to Coulomb Landau and to massless Landau. That is the claim to test with a proper search; the limits of the
polynomials alone are not.

## What not to claim

- **The massless kernel is not new**, nor is its reduction for isotropic data: cite the above.

- **Boltzmann is not a limit of this operator.** `rel_boltz` (massless, constant cross section) shares only the *basis* of the hot limit: "one basis, three
  collision operators", or four with the massless Landau.
- "The same basis" is true for the newer versions, L_k(r²/2) and L_k(r/2). The original manuscripts have L_k(r²) and L_k(r): the same spaces only.

## If it is taken up

1. The massless operator for l > 0, from the closed form above (check it first).
2. The cold and hot limits of the full tensor for l > 0, against the Coulomb code (copied data) and against 1.
3. One figure: the relaxation rates over θ, from the Coulomb values to the massless ones, scaled by θ^(3/2) and θ².
4. Lifshitz-Pitaevskii, and a proper search, before any claim of novelty.
