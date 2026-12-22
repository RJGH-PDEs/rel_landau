# Two beams relax: the Jüttner basis on data that is not round

> **Status:** exploratory, 2026-12-20. Axisymmetric data relax to the right (drifting) Jüttner, with exact conservation. The tensor times below are those of the old builder. Paper: appendix. The paper regenerates what it uses with its own scripts.

A proof of concept of the solver beyond round data (`juttner/round.py`): axisymmetric data (m = 0, any l), relativistic Landau
operator with the true kernel, units m = c = 1, time as the operator is written. Code: `juttner/axisym.py`; run: `run.py`.

**Question.** Does the Jüttner basis, extended to l > 0, give a working solver for anisotropic data: conservation, relaxation to the
right equilibrium, convergence in the number of functions?

**Answer: yes.** Two unequal counter-streaming beams (weights 0.7 and 0.3, drifting along ±z) relax to the *drifting* Jüttner with
their mass, momentum and energy. Mass, momentum and energy are exact (they match the closed-form values of the beams to 1e-14 and do not
move). The end state converges spectrally to the exact drifting Jüttner as functions are added (mild case: 4e-6, 1e-7, 6e-9).

**The basis.** Test functions phi_{k,l} = P_k^(l)(gamma) |p|^l Y_l(cos theta), with P_k^(l) polynomials in gamma orthonormal for
|p|^(2l) J(p) d^3p (Lanczos, one family per l) and Y_l = sqrt(2l+1) P_l; trial functions J phi_{k,l}, J the Jüttner at rest at theta = 0.8.
The mass matrix is the identity. 1 (k = l = 0), gamma (k = 1, l = 0) and p_z (k = 0, l = 1) are test functions, so mass, energy and
momentum are conserved exactly with the true kernel. |p|^l Y_l is a polynomial in p, so the basis is smooth at p = 0. For l = 0 it
is the round basis.

**Quadrature.** p: Gauss-Laguerre in x = (gamma - 1)/theta (alpha = 1/2), Gauss-Legendre in cos theta_p (the azimuth of p is free).
q: in spherical coordinates about the direction of p: the radius as in the round code (split at |p|, the kink), s = 1 - e_p.e_q by
tanh-sinh (the 1/|p - q| singularity), the azimuth about e_p by the trapezoid rule (exact: a trigonometric polynomial). Every function
is radial x angular, so the angles are summed first, for each pair of degrees, then the radii: the cost of an entry is that of the kernel.
Assembly is parallel over the radial nodes of p.

**Checks** (printed by `run.py`, and on a small size while building):
- The l = 0 block reproduces the round operator (`juttner/round.py`, a different angular quadrature) to 5e-12.
- Q(J, J) = 0 to 5e-14; the rows of 1, gamma, p_z are 0 to 5e-16 before they are set to 0; entries forbidden by parity
  (l_i + l_s + l_r odd) are 1e-16.
- The linear part does not couple different l (6e-15), is symmetric to 5e-12 (K+1 = 5, L = 3), and has exactly three zero rates: two at l = 0 (mass,
  energy), one at l = 1 (momentum).
- Refining every quadrature rule changes the tensor by 1e-11 (K+1 = 10, L = 8) and 1e-10 (K+1 = 12, L = 10).
- At the end, Q(f, f) = 6e-13: the end state is a fixed point of the discrete operator.

**The time stepper.** `juttner/evolve.py` steps with RK4 on the integrating factor (Lawson). Its fixed points are not those of the ODE.
That is harmless for round data, where the end state is the weight itself (g = 0). Here the end state drifts and has another
temperature, and Lawson stalled at a step-dependent "equilibrium" with Q(f, f) = 1e-4, worse as functions were added (stiffer rates).
Added `scheme='etd'` (ETDRK4, Cox and Matthews 2002, with the contour coefficients of Kassam and Trefethen 2005): the same exact linear part,
and fixed points exactly those of the ODE. It agrees with a finely stepped Lawson run to 1e-12 during the relaxation.

**Summary figures** (`summary.py [mild|separated|symmetric]` -> `<case>_summary.png`): f relaxing in the (p_x, p_z) plane,
mass, momentum and energy against their closed-form values (1e-14, constant in time), and the relative entropy H[f | J_eq] to the drifting
Jüttner, which decreases at every step to its floor (3e-13 mild, 2e-15 separated; at the floor it moves by rounding). Since log(J_eq / J)
is a combination of 1, gamma and p_z, H[f | J_eq] = H[f | J] - H[J_eq | J] exactly (checked: 0.1192 both ways, mild).

## Mild: u = 0.5, theta_b = 0.6 (`mild_*.png`)

Overlapping beams (one lopsided hump). End state: drifting Jüttner, U = 0.17168, theta = 0.73296.

| K+1, L | functions | tensor | f0 resolved to | ‖f − J_eq‖/‖J_eq‖ at t = 100 | negative mass |
|---|---|---|---|---|---|
| 8, 6 | 48 | 5 s | 2e-2 | 3.7e-6 | 1e-4 |
| 10, 8 | 80 | 8 s | 4e-3 | 1.4e-7 | 2e-5 |
| 12, 10 | 120 | 42 s | 7e-4 | 6.4e-9 | 8e-7 |

H[f | J] decreases from 0.19 to 0.0704 (its value at the drifting Jüttner), never increasing by more than 2e-10 (at the plateau; the
grid H leaves out the small negative part). Norms are those of L²(1/J), relative.

## Separated: u = 1, theta_b = 0.4 (`separated_*.png`)

Two distinct humps, at p_z ≈ +1 and −1; they merge into one drifting hump by t ≈ 2. End state: drifting Jüttner, U = 0.25529,
theta = 0.75438.

| K+1, L | functions | tensor | f0 resolved to | ‖f − J_eq‖/‖J_eq‖ at t = 100 | negative mass |
|---|---|---|---|---|---|
| 10, 8 | 80 | 8 s | 9e-2 | 3.2e-6 | 1e-2 |
| 12, 12 | 144 | 76 s | 2e-2 | 3.2e-8 | 3e-3 |
| 14, 16 | 224 | 219 s | 1e-2 | 2.1e-9 | 2e-3 |

The end state still converges spectrally, but f0 itself is resolved only to 1-9%: the projected f0 has small negative parts (up to 1e-2
of the mass), and the runs at 144 and 224 functions differ by up to 2e-2 during the relaxation. H[f | J] falls from 0.79 to 0.1409 (its
value at the drifting Jüttner); at 224 functions it rises once, by 3e-4 at t = 0.02, while f still has its negative parts (the grid H
leaves them out, and the scheme does not promise an entropy inequality). Conservation is as in the mild case: exact.

## Symmetric: the same humps, equal weights, basis at theta_eq (`symmetric_*.png`)

f0 = 0.5 J(+1) + 0.5 J(−1) at theta_b = 0.4: the humps of the separated case, but no momentum. The end state is the Jüttner at rest at
theta_eq = 0.80482 (from the energy), and the basis is centred there: the end state is the weight itself, a single coefficient, and an
exact fixed point (Q(J, J) = 0 to rounding). So nothing but time limits the approach, as for round data: at t = 100 the distance to it is
3.4e-12 for every size, and H[f | J] = 6e-24, still falling along a straight line. Odd l stay at 1e-17 (mirror symmetry).

| K+1, L | functions | tensor | f0 resolved to | ‖f − J‖/‖J‖ at t = 100 | negative mass |
|---|---|---|---|---|---|
| 10, 8 | 80 | 8 s | 9e-2 | 3.4e-12 | 9e-3 |
| 12, 12 | 144 | 74 s | 3e-2 | 3.4e-12 | 3e-3 |
| 14, 16 | 224 | 219 s | 1e-2 | 3.4e-12 | 2e-3 |

Mass and energy match the closed form to 4e-14, momentum is 2e-17 (exact: 0), all constant in time. H[f | J] rises twice, by 1e-3
relative at t = 0.01 and 0.1, while f still has its negative parts (up to 1e-3 of the mass then); afterwards it only decreases.

## Next

The general case (m ≠ 0): the same quadrature, with the azimuth of p no longer free. Other temperatures; data far from equilibrium
needs more functions (the separated case), or a basis centred elsewhere.
