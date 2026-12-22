# Audit of the mathematics

Session 2 of the clean-up, 2026-12-22, on the code at `dac1160`, plus two changes: the default numbers of radial (F1) and angular (F9) nodes. The code locations are those after session 3
(the clean-up of `juttner/`, which changed the numbers by at most 4e-15). One item per claim: statement, derivation
or citation, where it is in the code, the check, the status. The equations are those of `docs/notes/juttner_note/note.tex` ("the note"),
`note_long.tex` and `docs/notes/juttner_species/species.tex`.

    python3 paper/audit/run.py               the checks named below (~40 s, 4 processes)
    python3 paper/audit/radial_nodes.py      finding F1 at the sizes of the runs (~45 s) -> audit/radial_nodes.csv

Every measured value is in `audit/results.csv` (`run.py --save` rewrites it). "(tests)" marks a check of `tests/checks.py`.

**Status:** *symbolic* (sympy, exact), *derived* (the proof is here or in the note, read line by line), *numerical* (to the size stated),
*citation* (rests on a source), **open**. These are Claude's; the sign-off (date, initials) is Rodrigo's.

## Findings

No error of sign, constant or formula was found in the scheme, the kernel, the basis or the assembly. What was found:

| | Finding | Consequence | Proposed action | Decision |
|---|---|---|---|---|
| **F1** | **The default number of radial nodes, n_x = n + 36, was too small for many radial functions and for hot weights.** Largest error of T: 1e-13 at K+1 = 6, 5e-10 at 14, 2e-8 at 18, 1e-6 to 2e-4 at 24 and 32 (θ ≤ 1). At K+1 = 6 and θ = 10: 1e-7. No earlier check could see it: the conservation rows cancel at every node, and `layers` and `quadrature` share the radial nodes. | For θ ≤ 1 the error sits in the high-k entries: for k < n/2 it is ≤ 1e-10, and for the beams at (14, 12) and (18, 10) Q(f₀, f₀) is right to 2e-13 and 6e-12. At θ = 10 even the small tensor (6 functions) is affected. | **Done:** default 2n + 40, as `RoundOperator` has: ≤ 2e-11 for θ ≤ 1. It costs (2n+40)²/(n+36)² ≈ 2.2 times the radial work at n = 24. The golden outputs moved by at most 6e-12. The saved results in `experiments/` were made with n + 36. **Open:** θ ≫ 1 (2e-8 at θ = 10, K+1 = 6): more nodes, or a rule adapted to the branch point x = -2/θ. | 2n + 40: Rodrigo, 2026-12-22 |
| **F2** | The overflow of r^(2l) is not "near L ≈ 48": it depends on θ. The largest L that works is 65 at θ = 0.1, 46 at θ = 1, 36 at θ = 10. | Hot weights stop earlier. | State the formula of item 5; later, scale r^l by its size at the peak of the measure. | |
| **F3** | The note counts degrees 0 ≤ l ≤ L; the code has l < L (`L` = the note's L + 1), while `n` = K + 1. | Sizes quoted as (K+1, L) are easy to misread. | **Done:** stated in the docstring of `AxisymOperator`. The paper keeps the note's convention. | |
| **F4** | Note, "The radial polynomials": in the limits "the earlier bases are recovered". The *spaces* are. The earlier write-up has e^(-r²/2) L(r²) and e^(-r/2) L(r) (`main.tex`, lines 533 and 590), with polynomials orthogonal for W²; ours tend to e^(-r²/2) L(r²/2) and, with θ = 2, e^(-r/2) L(r/2), with polynomials orthogonal for W. | Same span for each K, different functions, different mass matrix (ours is 1). | **Done** in `note.tex`: "the earlier trial and test spaces are recovered", and why the polynomials differ. An identity mass matrix by this choice is not new (Lu and Shi, arXiv:2507.14243, see `rel_boltz/docs/prior_work.md`): cite in session 4. | Rodrigo, 2026-12-22 |
| **F5** | `evolve.py` said the fixed points of ETDRK4 are "exactly those of the ODE". Proved here: every steady state of the ODE is a fixed point. The converse is not claimed for any step. | Wording. | **Done:** docstring corrected. | |
| **F6** | `evolve.py`: the step is chosen once per output interval, from the time at its *start*, not continuously as 1% of t. | A long first interval is run with h = 0.01 throughout: safe, slower. | **Done:** docstring corrected. | |
| **F7** | The code's kernel loses a factor γ² of relative accuracy near p ∥ q, p ≈ q: its longitudinal part is O(\|p-q\|²/γ²) and is a difference of terms O(\|p-q\|²). | 3e-13 at \|p\| = 30: irrelevant for θ ≲ 1. | Known limitation. For very hot plasmas use the form of eigenvalues in item 1. | |
| **F8** | With 81 angular nodes the cross tensors of two species (θ = 0.3, 0.9) were right to 1e-12 only, and "layers against all the angles" did not see it (same s nodes). | Harmless. | **Done** with F9: now 4e-15. | |
| **F9** | **81 angular nodes (`n_c`) are too few for many degrees.** Largest error, in the block of the highest degrees: 2e-11 at L = 16, 2e-10 at 24, **9e-5 at 32**. Same blind spot as F1: both builders use these nodes. | Only the blocks of the highest degrees: the 3D runs at 32³ used them, with small coefficients there. Those runs were not repeated. | **Done:** default 121: 1e-12 at L = 32 (θ = 0.685). The cost is negligible (`layers`). Golden `mixture` moved by at most 1.7e-12. Beyond L = 32: check again. | |

## 1. Equation and kernel

**Kernel.** Φ = Λ S, with ρ = γ_p γ_q − p·q − 1, τ = ρ + 2, Λ = (ρ+1)²/(γ_p γ_q) (ρτ)^(-3/2), S = ρτ I − (p−q)(p−q)ᵀ + ρ(pqᵀ + qpᵀ).
- *Source.* Strain and Taskovic, arXiv:1806.08720v1, eqs. (2), (3), (11) to (14): read, identical, including the sign and the order of the two terms.
- With r = ρ + 1, S = (r²−1) I − ppᵀ − qqᵀ + r(pqᵀ + qpᵀ), the usual Beliaev-Budker form.
- *The form used in the code:* ρ = (|p−q|² + |p×q|²)/(γ_p γ_q + 1 + p·q), without cancellation at p = q, because (γ_p γ_q)² − (1 + p·q)² = |p−q|² + |p×q|².

**Null space, sign.** Let U = γ_q p − γ_p q = γ_p γ_q (p/γ_p − q/γ_q) and n = p × q. Then S U = 0, S n = ρτ n, S (U×n) = |U|² (U×n), with
ρτ = |U|² − |n|² = r² − 1 ≥ 0. So S ⪰ 0, and for p, q not parallel its null space is exactly the span of U (Strain-Taskovic, eqs. 29 to 31).

**Non-relativistic limit.** ρ ≈ |y|²/2, τ ≈ 2, y = p − q: Φ → (I − yyᵀ/|y|²)/|y|, with an error quadratic in |p|.

| Code | Check | Status | Sign-off |
|---|---|---|---|
| `round.kernel_scalars`, used by `round.kernel`, `layers.layer`, `check.node` | `kernel_identities`; `kernel_code` (60 digits, \|p−q\|/\|p\| down to 1e-8: 4e-16 of γ²Λρτ; F7); `vector_harmonics` tests `layer` | symbolic; numerical; citation | |
| | the original paper of Beliaev and Budker (1956) has not been read: only through Strain and Taskovic (session 4 did not get it either) | **open** | |

## 2. Weak form

Multiply by φ and integrate by parts once: ∫Qφ = −∬ ∇φ(p)·Φ (f(q)∇f(p) − f(p)∇f(q)). The boundary terms vanish: at infinity f decays
exponentially and Φ grows polynomially; on a sphere of radius ε around p = q, Φ = O(1/ε), the bracket is O(ε) and the area O(ε²).
- *Note:* the bracket is odd under p ↔ q and Φ is even, so averaging gives −½ ∬ (∇φ(p) − ∇φ(q))·Φ (…).
- *Code:* exchange p and q in the first term only: T_isr = ∬ ψ_s(p) ∇ψ_r(q)·Φ (∇φ_i(p) − ∇φ_i(q)), **with a plus sign**.
- *Relation:* Q_isr (note) = (T_isr + T_irs)/2. T itself is not symmetric in (s, r); the code symmetrises it. In `layers.py`, T = J_p − J_q.

The sign is confirmed independently: D is nonnegative (item 6), and the rates agree with the Coulomb paper and with Spitzer (tests).

| Code | Check | Status | Sign-off |
|---|---|---|---|
| `axisym.py` (docstring), `layers.assemble`, `round._assemble` | `weak_form`; `coulomb`, `spitzer` (tests) | symbolic; derived | |

## 3. Change of variables

x = (γ−1)/θ, r² = θx(2+θx), r dr = γ dγ = θ(1+θx) dx. Hence w r^(2l+2) dr = dμ_l = θ^(l+3/2)/Z e^(-x) (x(2+θx))^(l+1/2) (1+θx) dx.
- `Energy.jacobian` = r² (dr/dx)/√x = θ^(3/2) √(2+θx) (1+θx): smooth on x ≥ 0, θ√(2θ) at 0; the Gauss-Laguerre rule with α = 1/2 takes the rest, √x e^(-x).
  It has a branch point at x = −2/θ, which comes close to the interval when θ is large: the reason why hot weights need more nodes (F1).
- Z = 4πθ K₂(1/θ) e^(1/θ).
- θ → 0: dμ_l ∝ x^(l+1/2) e^(-x) dx (Laguerre, α = l + 1/2). θ → ∞: dμ_l ∝ x^(2l+2) e^(-x) dx (α = 2l + 2). Both with a first-order error, O(θ) and O(1/θ). See F4 for the wording.
- The basis functions and the weight converge too, one by one, to the Laguerre bases with identity mass matrix: the note's remark "one basis, two limits", with constants and signs (−1)^k. At fixed v the error is O(θ) in the cold limit and O(1/θ²) in the hot one. Fixed k and l; for the operator in the hot limit see item 12.

| Code | Check | Status | Sign-off |
|---|---|---|---|
| `round.Energy`, `axisym.__init__` | `measure`; `basis_properties` (Z to 4e-15; recurrences to 3e-5 at θ = 1e-5 and 2e-4 at θ = 1e3, and first order); `basis_limits` | symbolic; numerical | |

## 4. Basis

- **Mass matrix = 1:** by orthonormality of P_k^(l) for μ_l and of the harmonics. Checked with a quadrature the code does not use.
- **1, p, γ are test functions** for K ≥ 1, L ≥ 1 (note's L): P_0^(0) = 1; r Y_1m ∝ p_j; γ = 1 + θx is in the span of P_0^(0), P_1^(0).
- **Smooth at p = 0:** r^l Y_lm is a homogeneous polynomial in p, and γ is a smooth function of |p|².
- **Complete** in H = L²(w⁻¹dp): expand f/w in harmonics; each coefficient is r^l g(x) with g ∈ L²(μ_l), and polynomials are dense there because
  ∫e^(εx) dμ_l < ∞ for ε < 1 (a classical theorem for measures with an exponential moment).
- **What can be represented:** f_h → f needs f ∈ H. For a Jüttner at θ_b with four-velocity U, along U,
  log(f²/w) = r [1/θ − 2(U₀−U)/θ_b] + O(1), and it is smaller in every other direction. Since (U₀−U)(U₀+U) = 1, the slope is negative exactly when
  **θ > (U₀+U) θ_b/2**. At equality the integral diverges too. At rest: θ_b < 2θ. (The same as θ' < 2θ(U⁰−|U|), `note_long.tex`, Prop. (c).)

| Code | Check | Status | Sign-off |
|---|---|---|---|
| `axisym.basis`, `radial`, `moments` | `basis_properties` (mass matrix 1e-14, moments 2e-13) | derived; numerical | |
| `experiments/juttner_bump/README.md` | `representability` (slope; the norm converges at θ_b = 1.8θ and diverges at 2.2θ) | derived; numerical | |
| completeness | an exponential moment makes μ_l determinate (Cramér), and then polynomials are dense in L²(μ_l) (M. Riesz): Akhiezer, pp. 42-49, as quoted by Berg and Christensen (1981), see `docs/literature.md` | derived; citation (Akhiezer's book itself not read) | |

## 5. Lanczos

The recurrence x P_k = b_{k+1} P_{k+1} + a_k P_k + b_k P_{k−1} comes from Lanczos with full reorthogonalisation, on the measure discretised with 600
generalised Gauss-Laguerre nodes. The reference has neither: moments to 110 digits and a Cholesky factorisation of the Hankel matrix.
- a_k and b_k are right to 5e-15 for degrees ≤ 31, θ from 0.01 to 10, l up to 31, and at l = 45, θ = 1.
- **Overflow (F2):** with x_max = 2353.5, the last of the 600 nodes, and r_max² = θx_max(2+θx_max), the largest number of degrees is
  L = ⌊ln(1.8e308)/(2 ln r_max)⌋ + 1. It predicts the failure exactly at θ = 0.1, 1 and 10.

| Code | Check | Status | Sign-off |
|---|---|---|---|
| `round.orthonormal`, `values`, `roots_genlaguerre` | `recurrence_cold`, `recurrence_unit`, `recurrence_hot`; `overflow` | numerical | |

## 6. Conservation, equilibrium, linearised operator

- **Conservation.** For φ = 1, p_j, γ, ∇φ(p) − ∇φ(q) = 0, 0, p/γ_p − q/γ_q; Φ is symmetric and annihilates the last. The integrand vanishes
  *pointwise*, so the rows are zero for any quadrature: they say nothing about its accuracy. The code sets them to 0 after recording their size.
- **Equilibrium.** ∇log w = −p/(θγ), so the bracket is −w(p)w(q)(p/γ_p − q/γ_q)/θ, annihilated by Φ.
- **Linearisation.** D = −(Q(w,·) + Q(·,w)) = −2Q[:, w, :] has entries ½∬ w w (∇φ_i(p) − ∇φ_i(q))·Φ(∇φ_j(p) − ∇φ_j(q)): symmetric, nonnegative. Its
  kernel is exactly span{1, p, γ}: proof in `note_long.tex`, Prop. (c), read and correct (take q = 0; then independent p and q force λ constant).
  The computed D is not symmetric by construction, so its asymmetry is a true measure of the quadrature.
- **Against closed forms from the literature** (added after session 5). Metens and Balescu, Phys. Fluids B 2 (1990) 2076, give three electron-electron matrix elements with Bessel functions:
  (95) for l = 1, (98) for l = 2, (96) for l = 0. With z = 1/θ, their product (82) is ∫ g h w d³p/γ, their operator is C_L = p⁰K/c, and K = 2π r_e² c n lnΛ Q (our time unit), so
  each formula becomes a value of E[h] = ⟨h, D h⟩, where E does not see the invariants:
  - (95): E[p_z(γ − K₃/K₂)] = 8/(3 z⁶ K₂²) [(16z² + z⁴/2) K₀(2z) + (24z + 9z³/2) K₁(2z)];
  - (98): E[(3p_z² − p²)/√6] = 16/(5 z⁶ K₂²) [(z⁵/2 + 121z³/6 + 40z) K₁(2z) + (9z⁴/2 + 112z²/3) K₀(2z)];
  - (96): E[γ²] = 8N²/(z⁶ K₂²) [(12 + z²/2) K₁(2z) + 4z K₀(2z)] (4/3 − c)/((5 − 3c) ĥ − 3c), with ĥ = zK₃/K₂, c the ratio of the heat capacities, c/(c−1) = z² + 5ĥ − ĥ², and N² the squared
    norm in (82) of the part of z²γ² orthogonal to 1 and γ.

  K_n without argument is K_n(z). No constant is fitted, so the kernel, its prefactor and the time unit are tested together with the radial and angular rules, by a source that shares nothing with the code.
  It covers the linearised operator at l ≤ 2 and low k only. The 1e-11 at l = 0 is at θ = 0.05 and mostly rounding in evaluating (96), which cancels when cold: with (96) in 50 digits it is 2e-12
  there, 1e-13 at θ = 0.1 and 3e-14 at θ = 1 (one run, not saved).

| Code | Check | Status | Sign-off |
|---|---|---|---|
| `axisym.__init__`, `linearized`; `layers.assemble` | `linearised` (rows 6e-16, Q(w,w) 2e-14, asymmetry 4e-14, zero rates 2, 1, 0, 0, 0, 0 for l = 0 to 5) | derived; numerical | |
| `linearized`; `round.kernel_scalars`; `units.time_unit` | `closed_forms` (2e-14, 6e-14 for l = 1, 2; 1e-11 for l = 0) | numerical, against a citation | |

## 7. Rotations

- Φ(Rp, Rq) = RΦ(p, q)Rᵀ for R ∈ O(3), so Q commutes with rotations. The trilinear forms on degrees (l_i, l_s, l_r) that are invariant under rotations
  form a space of dimension 1 if |l_s−l_r| ≤ l_i ≤ l_s+l_r, and 0 otherwise. The Gaunt integral G is one of them, and nonzero when l_i+l_s+l_r is even; the
  inversion p → −p removes the odd sums. Hence **Q = A·G**, and A = Q/G at m = 0, where G ≠ 0 for every allowed triple.
- Consequently the whole 3D operator is right if it is equivariant and right at m = 0. Both are checked.
- (s, r): A is stored for l_s ≥ l_r, after symmetrising, and those blocks count twice.
- *Convention:* Ŷ = √(4π) Y, Condon-Shortley phase; φ_{0,1,m} ∝ (−p_x, −p_y, p_z) for m = 1, −1, 0. The same in `harmonics`, `sparse_gaunt` and `moments`.

| Code | Check | Status | Sign-off |
|---|---|---|---|
| `full.FullOperator`; `harmonics.py`: `sparse_gaunt`, `harmonics` | `rotations` (random f and R: 3e-15; blocks outside the rules: 4e-15); `full_small`, `rotation` (tests) | derived; numerical | |

## 8. Vector-harmonic reduction

For fixed radii, L[σ](e) = ∫Φ(r_p e, r_q e')σ(e')de' commutes with rotations. The fields of degree ν are three copies of one irreducible
representation (V, W, X), so by Schur's lemma L acts on them by a 3×3 matrix that does not depend on m. V, W and X have opposite parity and
Φ(−p,−q) = Φ(p,q), so X decouples: five numbers vV, vW, wV, wW, xX.
- **At the pole.** V_ν·e = −(ν+1)Y and W_ν·e = νY, with the same tangential part. If L[F] = c_V V + c_W W has radial part t₀ (on m = 0) and tangential part S (on m = 1,
  after dividing by P_ν'(1) = ν(ν+1)/2), then −(ν+1)c_V + νc_W = t₀ and c_V + c_W = S, so **c_W = (t₀ + (ν+1)S)/(2ν+1)**, c_V = S − c_W. For X, X(pole) = −P_ν'(1) e_x.
- **Why Coulomb has no X.** There Φ = ∇_p∇_p|p−q| = −∇_p∇_q|p−q|, so L[X] = −∇_p∫∇_q|p−q|·X, and X is tangential with zero surface divergence: the
  integral vanishes. The relativistic Φ is not such a double gradient, and xX is not small: at least 1e-2 of the largest coefficient in the cases checked.

| Code | Check | Status | Sign-off |
|---|---|---|---|
| `layers.layer`, `Sphere`, `parts` | `vector_harmonics` (general points, plain product rule on the sphere: 1e-13; Coulomb L[X] = 4e-14); `builders` (tests) | derived; numerical | |

## 9. Quadrature

- **Radial.** Outer: Gauss-Laguerre, α = 1/2. Inner: split at the kink |p| = |q|; x_q = x_p u² below, where r is smooth in u; Gauss-Laguerre in x_q − x_p above.
- **Independent check.** Another rule for both radii (Gauss-Legendre panels in √x, split at the kink) and no Laguerre nodes: agreement to 1e-13 at K+1 = 6 for θ = 0.01,
  0.3, 1 with the default nodes, and at θ = 10 with 180 nodes. **The old default n + 36 was not enough for larger K, and 2n + 40 is still not for θ ≫ 1: F1**, table in `audit/radial_nodes.csv`.
- **Angle s = 1 − e_p·e_q.** tanh-sinh for the 1/|p−q| singularity: 121 nodes give 1e-14 at low degrees and 1e-12 at L = 32 (81 did not: F9).
- **Azimuths.** Trapezoid rule, exact by trigonometric degree: at most 2 in `layer` and `Sphere`, which use 8 nodes.

| Code | Check | Status | Sign-off |
|---|---|---|---|
| `round.outer_rule`, `round.inner_rule`, `layers.pairs`, `round.tanh_sinh` | `radial_rule_cold`, `radial_rule_unit`, `radial_rule_hot`; `node_counts`; `angular_nodes` | numerical | |
| the default n_x | `default_nodes`; `audit/radial_nodes.py` | numerical for θ ≤ 1; **open** for θ ≫ 1 (F1) | |

## 10. Time stepping

g = f − w obeys g' = −Dg + Q(g, g), D diagonalised once.
- **ETDRK4** (Cox-Matthews; coefficients by the contour mean of Kassam-Trefethen). If N(y*) = −λy*, the stages a, b, c equal y* and so does the step, because
  f₁ + 4f₂ + f₃ = (e^c − 1)/c. So steady states are kept for any step size.
- **Lawson RK4** leaves a steady state at its second stage, e^(c/2)(1 − c/2)y* ≠ y*, unless N = 0 there (w itself).
- **Zeroed rows:** in exact arithmetic they are 0; set to 0, the invariants are constant to the last digit.

| Code | Check | Status | Sign-off |
|---|---|---|---|
| `evolve.steps`, `evolve.evolve`, `etd_coefficients` | `etd_fixed_points`; `etd_code` (5e-14, −1e6 ≤ λh ≤ 0); `stepping` (order 4; a drifting Jüttner stays to 2e-16, with Lawson it moves by 5e-8; invariants unchanged at t = 400) | symbolic; numerical; F5, F6 | |

## 11. Several species (appendix)

With u = p/(m_a c), g_a = (m_a c)³ f_a and time in units of m₁²c²/(C₁₁n₀): K_ab = Z_a²Z_b²/μ_a, weights 1/μ_a and 1/μ_b (species.tex, eq. 2): re-derived.
- **Pairs.** Since μ_aK_ab = μ_bK_ba, testing with μφ leaves only ∇φ(u) − ∇φ(v): momentum and energy. With φ = log g the pair gives −Z_a²Z_b² ∬ g_a g_b D·ΦD ≤ 0, D = A/μ_a − B/μ_b.
- **Equilibrium.** μ_aθ_a equal for all a ⇔ common temperature T; then the bracket is parallel to V(u) − V(v).
- These identities fix K_ab only up to a symmetric factor in (a, b). The Spitzer rate fixes that factor.
- *Assumption:* equal Coulomb logarithms.

| Code | Check | Status | Sign-off |
|---|---|---|---|
| `species.Mixture`, `layers.parts` | `species_bookkeeping`; `radial_rule_species` (heavier species at p, then at q: 4e-15; F8); `species_cross`, `species_structure`, `spitzer` (tests) | symbolic; numerical | |

## 12. The massless limit (added at Rodrigo's request)

Let |p|, |q| → ∞ at fixed directions e = p/|p|, f = q/|q|, c = e·f. Then γ ≈ |p|, ρ ≈ |p||q|(1−c), Λ ≈ 1/(|p||q|ρ), and (p−q)(p−q)ᵀ is negligible against ρτ and ρ pqᵀ. So
**Φ → M = (1−c) I + efᵀ + feᵀ**: it depends on the directions only and is bounded.
- *Structure.* M(e−f) = 0, M(e×f) = (1−c) e×f, M(e+f) = 2(e+f). So M ⪰ 0, and 1, p and |p| are conserved, since ∇|p| = e.
- *Not uniform.* For 1−c ≲ 1/γ² the mass still matters; the limit is at fixed angle.
- *Scaling.* With p = θv, Q ≈ θ⁻² Q_massless, in the hot limit of the basis (item 3).
- *Low rank.* M has degree 1 in f, so L[·] of item 8 vanishes for ν ≥ 3.
- *Round data.* e_q·M e_p = e_q·M e_q = 1 + c, both with integral 2 over c. Hence, with ⟨·⟩ the mean over v²e^(-v)/2 in v and v',
  T_isr = ⟨P_s(v) (P_r' − P_r)(v') (P_i'(v) − P_i'(v'))⟩: polynomials only, an exact Gauss rule, no kink. An independent reference for the solver at large θ.

This is a Landau operator, not the Boltzmann operator of `rel_boltz` (constant cross section). The kernel is known: Mueller, arXiv:hep-ph/9909388, eq. (8); Blaizot, Liao, McLerran, arXiv:1305.2119, eq. (6) (`docs/notes/unified_limits.md`).

| Code | Check | Status | Sign-off |
|---|---|---|---|
| `RoundOperator`, `layers.layer` | `massless_kernel`; `massless` (θ²Q against it, K+1 = 5: 1.4e-3 at θ = 100, and decreasing; degrees ν ≥ 3: 4e-6 at \|p\| ~ 1e3) | symbolic; numerical (l = 0 only for the full operator) | |

## Not covered

- The numbers of the experiments (session 5) and the literature (session 4).
- The 3D assembly at 24³ to 32³ was not rebuilt: F1 was measured on single blocks at those sizes, not on the blob runs.
- The plotting was only read. `diagnostics.entropy` is checked against the closed form for a Jüttner (`entropy_code`): 1e-14 at rest, 1e-7 drifting with (24, 14) functions, converging.
- The saved results of `experiments/` predate F1 and F9 and were not recomputed; the paper regenerates what it uses (session 5).
