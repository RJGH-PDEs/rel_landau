# Relaxation under the relativistic Landau operator, round data

> **Status:** exploratory, 2026-12-20. Round data relax to the Jüttner; the round operator matches the Coulomb paper's in both limits. Paper: the Coulomb comparison supports the checks (`coulomb_rates_n12.csv` is also read by `tests/checks.py`). The paper regenerates what it uses with its own scripts.

A first try at Rodrigo's relativistic scheme (`main.tex` in the write-up repo), with the weight its conclusion
asks for: the Jüttner equilibrium. Started on 2026-12-20 in `coulomb_landau`, moved here the same day. Self-contained: the code is in `juttner/` and imports nothing from the old pipeline (`legacy/`) or from `coulomb_landau`. Only round data (l = 0) so far. Units m = c = 1; theta = kT/mc^2 = 1; time as the
operator is written, with no constants (as in the Coulomb paper).

**Question.** With the Jüttner weight, does the scheme relax round data to the Jüttner, with a good tail and no cusp at p = 0?

**Answer: yes.** Two Jüttners, at theta = 0.5 and 1.5, with the mass and energy of the one at 1, relax to it (`relaxation.png`). H decreases
at every step, from 0.11 to 1e-15 by t = 100. Mass and energy are conserved exactly (their coefficients stay at 5e-16), and f stays positive
(negative mass below 1e-20). K+1 = 20 and 30 give the same H to 3e-6. The tail relaxes last, from the inside out. Everything takes a second.

**The basis** (`juttner/round.py`): test functions P_k(gamma), polynomials in gamma = sqrt(1 + |p|^2), orthonormal for the Jüttner
measure; trial functions J P_k. This is Rodrigo's scheme with one choice of radial space: 1 and gamma are test functions, so his discrete
energy is exact and no change to the kernel is needed, and Q(J, J) = 0. Why it fixes the two old problems: the Gaussian weight is smooth at 0
but its tail is too thin (J is not even in its space), the weight e^{-r} has the right tail but a cusp at 0; e^{-gamma} has neither problem.
In the limit theta -> 0, polynomials in gamma become polynomials in |p|^2/2: the basis of the Coulomb paper. This basis is the one of the relativistic
method of moments (Israel-Stewart; Denicol et al. 2012; de Brito and Denicol 2024): credit it. Literature: `docs/history/juttner_proposal.md`.

**Checks** (printed by `run.py`):
- The same code with the Coulomb kernel reproduces the round operator of the Coulomb paper, an independent code (Gabe's quadrature): decay rates
  to 1e-13, up to K+1 = 30. Its rates for n = 12 are saved in `coulomb_rates_n12.csv` (from `coulomb_landau`, `landau/radial.py`, commit b1de4cc).
- The kernel: the two forms in `main.tex` (Strain-Taskovic, and Lambda S(u, z)) agree to 2e-14, and Phi u = 0.
- Q(J, J) = 0 to 4e-15; D symmetric to 3e-15, nonnegative, with exactly two zero rates (mass, energy). More nodes change Q by 1e-10.
- theta -> 0: the rates times theta^(3/2) tend to the Coulomb rates, off by 18% at theta = 0.01 and 1.9% at 0.001 (linear in theta).

**A spectral gap** (`gap.py`; expected: Lemou 2000 proves the linearised relativistic operator has one) Unlike Coulomb, the slowest rate does not go down as functions are added: 0.15672 from K+1 = 20 to 120
(Coulomb: 0.046 to 0.017). The next rates converge too, and the rest pile up near 0.184: isolated eigenvalues below a continuous spectrum.
Plausible physically (speeds are bounded by c, so fast particles do not stop colliding), and **only l = 0 and theta = 1**. The value 0.15672
is to be compared with Lemou's bound and Luo and Yu (2016).

**How.** Quadrature: x = gamma - 1 by Gauss-Laguerre with alpha = 1/2; the second radius split at the first (the kink, as in Section 3 of
the Coulomb paper); the angle by tanh-sinh, for the 1/|p - q| singularity. The Gauss-Laguerre weights are computed with relative accuracy: with
scipy's, or from eigenvectors, the tiny weights at large x carry noise of 1e-16, which the huge polynomials there amplify (this broke K+1 = 12).

| Script | Does |
|---|---|
| `run.py` | the checks, the runs with K+1 = 20 and 30, `relaxation.png`, `relaxation.npz` (1 s) |
| `coulomb_rates_n12.csv` | the rates of the Coulomb paper's round operator, for the first check |
| `gap.py` | the slowest rates up to K+1 = 120, `gap.csv` (1 min) |

Run from anywhere: `python3 experiments/juttner_relaxation/run.py`.

**Next:** data that is not round (the beams: axisymmetric, needs l > 0 and the angular integrals); other theta; the literature on the gap.
