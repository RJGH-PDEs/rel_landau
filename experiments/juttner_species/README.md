# Two species (axisymmetric)

> **Status:** exploratory, 2026-12-21 and 22. Two species, up to the electron-proton mass ratio, and the Spitzer limit. Paper: appendix. The paper regenerates what it uses with its own scripts.

The scheme of `docs/notes/juttner_species/species.tex`, code `juttner/species.py`. Each species has its own Jüttner basis at
θ_a = T / μ_a, with T the common end temperature computed a priori from the total energy. Only the mass bookkeeping is new:
K_ab = Z_a² Z_b² / μ_a, with weights 1/μ_a and 1/μ_b on the two terms. The cross tensors P^{ab} and R^{ab} are built by
`juttner/layers.parts`, which is the one-species builder with a different basis at p and at q (heavier species on the outer radial
variable).

```bash
python3 checks.py           # ~45 s
python3 run.py equal        # ~2 min   -> equal.npz, equal.png
python3 run.py ratio4       # mass ratio 4
python3 run.py ratio25      # mass ratio 25
python3 run.py proton       # electrons and protons, ~6 min
python3 spitzer.py          # against Spitzer, ~2 min
```

## Checks (`checks.py`, 2026-12-21; sizes K+1 = 5–6, L+1 = 4–5)

| check | result |
|---|---|
| cross tensors, layers against an all-angles quadrature (`brute`), θ = (0.3, 0.9), (0.05, 0.6) | 6e-15 |
| the same with the lighter species outside, for `brute` only (θ = 0.9, 0.3; more nodes) | 7e-13 |
| one species: `Mixture` against `AxisymOperator` | 3e-16 |
| identical species: the sum of the two equations against one species for the sum | 3e-16 |
| invariant rows (momentum, energy) of P^{ab} against R^{ba}, before they are made exact | ≤ 7e-16 |
| d/dt of the masses, total momentum and total energy for random data (μ = 1, 4, 25) | ≤ 3e-15 as computed, ≤ 2e-16 made exact |
| equilibrium B(E, E) with θ_a = T / μ_a (μ = 1, 4, 25) | ≤ 2e-14; with θ_2 30% off: 3e-2 to 2e-1 |
| linearised operator: asymmetry in Σ_a \|F^a\|²/n_a; smallest eigenvalue | 2e-14; -7e-17 (four zero modes, then 2e-2 to 8e-2) |

The checks are sensitive to the masses. With K_ab = Z²Z²/μ_b, K_ab = Z²Z², or no 1/μ weights in place of the right factors,
momentum is off by 0.2 to 0.6, the asymmetry is 0.1 to 0.3, and, without the weights, B(E, E) = 2 (μ = 4).

## Runs (`run.py`)

Species 1 (mass ratio 1) is a Jüttner at T0 = 0.4 drifting with four-velocity +0.2 along z. Species 2 (mass ratio μ) is a Jüttner at
T0 = 0.15 drifting the other way, with zero total momentum. Densities and charges are 1. Temperatures are in units m_1 c². The end
state is the basis weight of each species, at rest, at a common T. Sizes are K+1, L+1 = (10, 8) and (14, 12), i.e. 160 and 336
functions for the two species together.

| case | U (species 1, 2) | end T (exact) | T_a at the end, both sizes | slowest rate | masses, momentum, energy (largest change) | entropy | negative mass | (10, 8) vs (14, 12): f, T_a | cost of (14, 12) |
|---|---|---|---|---|---|---|---|---|---|
| `equal` (μ = 1) | +0.2, -0.313 | 0.3091084565 | all 10 digits | 1.76 | ≤ 5e-15 | 0.84 → 1e-27, no rises | ≤ 4e-5 | 6e-3, 6e-7 | 9 s + 100 s |
| `ratio4` (μ = 4) | +0.2, -0.101 | 0.3128408453 | all 10 digits | 1.14 | ≤ 7e-15 | 0.64 → 4e-27, no rises | ≤ 2e-6 | 5e-3, 2e-5 | 9 s + 104 s |
| `ratio25` (μ = 25) | +0.2, -0.017 | 0.3148504530 | all 10 digits | 0.35 | ≤ 4e-15 | 0.56 → 8e-27, no rises | ≤ 8e-7 | 5e-3, 3e-4 | 9 s + 119 s |
| `proton` (μ = 1836.15) | +0.2, -0.0002 | 0.3153217035 | all 10 digits | 0.0060 | ≤ 2e-13 (see below) | 0.54 → 9e-25, no rises | ≤ 9e-7 | 3e-3, 2e-5 | 9 s + 341 s |

The drifts decay from 0.44 to ~1e-16. The distance to the end state falls from 1.3–1.6 to ~1e-13. Runs end at t = 30 / (slowest rate).
The temperatures in panel (a) are μ_a θ(⟨γ⟩_a): they include the energy of the drift, and they meet the end T only once the drifts are gone.

- **Mass ratio and time.** Equilibration slows as μ grows: the slowest rate falls from 1.76 to 0.35. For electrons and protons (μ = 1836)
  energy exchange takes ~μ self-collision times, so runs to equilibrium will be long, but the linear part is exact in the stepper.
- **Size differences grow with μ** (temperatures differ by 6e-7, 2e-5 and 3e-4 between the two sizes). This is resolution, not
  quadrature: for μ = 25 at (10, 8), doubling the radial nodes (n + 36 to n + 80) changes the tensors by 3e-11 and the temperatures
  over the run by 7e-15. It is not yet clear which species limits it.
- The initial relative entropy changes between sizes (0.79 against 0.84 for `equal`). That is a diagnostic issue: H is evaluated on
  the truncated series, which converges slowly in the tail of the hotter species (T0 = 0.4 > T).

### Electrons and protons (`proton`, μ = 1836.15)

At the end T = 0.3153 (160 keV), the proton basis has θ = 1.7e-4, so the two bases differ by 1836 in θ. The checks hold at this ratio,
at K+1 = 6, L+1 = 5:

| check | result |
|---|---|
| cross tensors, proton at p, electron at q: layers against all angles | 4e-15 |
| radial nodes n + 36 against n + 90 (electron-proton, proton-electron, proton-proton) | 2e-12, 8e-13, 1e-11 |
| invariant rows before they are made exact; d/dt of the invariants for random data | 8e-18; ≤ 1e-15 (≤ 3e-17 made exact) |
| equilibrium B(E, E), relative | 2e-14 |
| linearised operator: asymmetry; smallest eigenvalue; rates | 1e-14; -1e-16; from 6.1e-3 to 25 |

The other ordering (electron at p) cannot be checked by `brute`, which always has p outside. It is covered by the symmetry of the
linearised operator, which pairs P^{ep} and R^{ep} with P^{pe} and R^{pe} from the other radial rule.

The time scales separate. The drifts relax by t ≈ 50 (momentum exchange). The temperatures meet at t ≈ 10³ (energy exchange, slowest
rate 6.0e-3). The run goes to t = 5041 with steps of 0.5% of t and no cap. Against steps of at most 0.5 (10 times slower) the
temperatures differ by 9e-8 at (10, 8). With steps of 1% of t they differ by 6e-7.

The invariants change by 2e-13 by the end, against ~1e-15 in the shorter runs. This is rounding in the integrator, not the scheme.
The propagator V e^{-λh} V^T has eigenvectors that are orthogonal to the invariants only to ~1e-16, and ~4600 steps add that up. The
right-hand side conserves to ~1e-17. Setting the zero eigenvalues to exactly 0, or holding the invariant components of y fixed, does
not change it, so neither was kept.

The exchange rate is not compared with a formula: at T = 0.3 the electrons are relativistic, so Spitzer's rate does not apply as it is.

## Spitzer (`spitzer.py`, 2026-12-22, ~2 min)

**Reference.** It is derived from the normalised equation of the note, in the limit Φ → (|y|²I − yy)/|y|³. For two Maxwellians
(change to centre-of-mass and relative velocities; Φ kills the relative velocity, tr Φ = 2/|y|):

dT_a/dt = ν_ab (T_b − T_a),   ν_ab = (8 / 3√(2π)) Z_a²Z_b² n_b √(μ_aμ_b) / (μ_a T_b + μ_b T_a)^{3/2}   (units m_1 c², time t_0)

This has Spitzer's mass and temperature dependence. Converted with the Landau constant e⁴lnΛ/(8πε₀²), its prefactor is 1.75e-19
(cgs, T in eV), against 1.8e-19 in the NRL formulary. The time unit and K_ab = Z²Z²/μ_a of the note therefore carry the physical rate.

**Initial exchange rate** of two Jüttners at (2s, s), scheme / Spitzer − 1, at K+1 = 24 (K+1 = 16 agrees to ≤ 1e-7):

| pair | s = 1e-2 | 1e-3 | 1e-4 | 1e-5 |
|---|---|---|---|---|
| electron-electron (μ = 1) | 6.5e-3 | 6.3e-4 | 6.3e-5 | 6.3e-6 |
| μ = 4 | 4.0e-3 | 3.7e-4 | 3.6e-5 | 3.6e-6 |
| μ = 25 | 3.1e-3 | 2.7e-4 | 2.7e-5 | 2.7e-6 |
| electron-proton (μ = 1836.15) | 2.9e-3 | 2.5e-4 | 2.5e-5 | 2.5e-6 |
| electron-alpha (μ = 7294.3, Z = 2) | 2.9e-3 | 2.5e-4 | 2.5e-5 | 2.5e-6 |

The difference is exactly ∝ T: it is the first relativistic correction, ≈ 0.63 s for equal masses and ≈ 0.25 s for electron-ion. So the
scheme reproduces Spitzer's rate in the limit, including the mass ratio and Z² (alpha particles). The energy given by one species is
taken by the other to ≤ 2e-15.

**In time** (cold electrons at s = 1e-4, i.e. 102 and 51 eV, against heavy species with μ = 459, 1836 and 7345):

| μ | exchange time | \|T − T_Spitzer\| / s | \|T − T_(scheme's Jüttner rate)\| / s | electrons from a Jüttner |
|---|---|---|---|---|
| 459 | 1.2e-3 | 4.7e-3 | 4.5e-3 | 1.0e-2 |
| 1836 | 4.9e-3 | 1.3e-3 | 1.2e-3 | 3.0e-3 |
| 7345 | 2.0e-2 | 4.3e-4 | 3.0e-4 | 8.0e-4 |

The temperatures follow Spitzer's to ~1e-3 for electron-proton. The remainder is ∝ m_e / m_i (a factor ~4 per factor 4 in μ), and it is
there against the scheme's own rate for Jüttners as well. So it is not the rate: it is what Spitzer leaves out by assumption.
- The electrons do not stay Maxwellian. Their energy exchange with the heavy species depends on velocity, and their self-collisions are
  only ~m_i/m_e times faster, so they are distorted by ~m_e/m_i (3e-3 for protons).
- The protons stay within 1e-5 of a Jüttner: a heavy species in a fast light bath sees a nearly Ornstein–Uhlenbeck operator, which
  keeps Gaussians Gaussian.
- K+1 = 16 and 24 give the same deviation (1.2e-3 and 1.4e-3 at μ = 1836), and halving the steps changes the temperatures by 3e-7 s.
- The end temperature is the exact one to 9 digits. Spitzer's ODE ends at 1.5 s instead of 1.500109 s, because it uses the
  non-relativistic heat capacity.

**Conservation in the cold runs is worse: masses 5e-10, energy 1e-10.** This is rounding in the integrator, amplified by stiffness. At
s = 1e-4 the rates reach 1.3e7, and the linear and nonlinear parts cancel to ~1e7 × rounding in each step. The scheme's right-hand
side still conserves to ~1e-15. A better splitting for cold data (e.g. linearising about each species' own Jüttner) would remove it.

## Not done yet

- 3D (all m): the cross blocks have no (s, r) symmetry, so `juttner/full.py` needs both orders of (l_s, l_r) for them.
- The relativistic exchange rate (beyond the first correction) against the literature.
