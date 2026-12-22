# A Galerkin-Petrov scheme for the relativistic Landau equation, with the Jüttner weight

> **Historical** (2026-12-20). Kept as written: the plans are done or superseded, and its paths are the old ones. For the present state see `README.md`; the literature is superseded by `docs/literature.md` (session 4). In particular the last paragraph is wrong: Shiroto and Sentoku (2019) solve the nonlinear equation on a 3D momentum grid.

Written on 2026-12-20, at Rodrigo's request (first in `coulomb_landau`, moved here the same day). First try:
`experiments/juttner_relaxation/` and `juttner/round.py`.

## What we propose

Rodrigo's scheme (`~/Documents/Research/Latex/Relativistic Landau/main.tex`): Galerkin-Petrov, trial functions = weight x radial
polynomials x solid harmonics, test functions = the same without the weight, after Gamba and Rjasanow. With two choices, the ones
its conclusion asks for:

1. **The weight is the Jüttner equilibrium** J = exp(-gamma/theta), gamma = sqrt(1 + |p|^2).
2. **The radial polynomials are polynomials in gamma** (in x = (gamma - 1)/theta), orthonormal for the Jüttner measure, built by
   Lanczos from a Gauss-Laguerre rule (weights computed with relative accuracy). Test functions P_k(gamma) r^l Y_lm, trial J P_k r^l Y_lm.

What follows from these two choices:
- **Exact conservation of mass, momentum and energy** by the test functions alone: 1, p and gamma are test functions, and the kernel
  annihilates u = p/gamma_p - q/gamma_q. Rodrigo's discrete energy (projection of gamma onto the test space) becomes gamma itself,
  so his modified kernel is the true kernel. *Seen: energy constant in every digit to t = 100 (round data). Momentum (l = 1) not yet run.*
- **Q(J, J) = 0, and a symmetric, nonnegative linearised operator**, so the time stepper of the Coulomb paper (f = w + g, linear part
  exact) carries over. *Seen: Q(J, J) = 4e-15, D symmetric to 3e-15.*
- **A basis smooth at p = 0 with the exponential tail of the equilibrium.** The Gaussian weight cannot represent J at all (J/w grows
  like exp(r^2/2 - r)); e^{-r} times polynomials in r has a cusp at p = 0. These were the two failures of the earlier attempts.
- **Rotations:** the operator commutes with rotations (Rodrigo's extra notes), so Q = A G, the rules on l and m, storing only A and G,
  and the round and axisymmetric reductions all hold, as in the Coulomb paper (after Hanke and Torrilhon).
- **The nonrelativistic limit** theta -> 0: polynomials in gamma become polynomials in |p|^2/2, the basis of the Coulomb paper; the
  rates times theta^(3/2) tend to the Coulomb rates (seen: 1.9% off at theta = 0.001, linear in theta).

What it costs: the closed-form angular integrals of the Coulomb paper (Gabe's layer potentials) do not apply, because the relativistic
kernel is not a function of p - q. For round data the angle is one variable (c = e_p . e_q), done by tanh-sinh. For l > 0: to be built,
probably through Legendre expansions in c that stop exactly (Funk-Hecke).

## Has it been done? (searched on 2026-12-20; to be read in full before any claim)

How we searched: web searches from several angles; every paper citing nine key works (Hirvijoki-Adams 2017, Shiroto-Sentoku 2019,
Hirvijoki 2019, Braams-Karney 1987, Gamba-Rjasanow 2018, NORSE 2016, Daniel-Taitano 2020, Luo-Yu 2016, Strain-Taskovic 2019:
196 works, abstracts scanned through OpenAlex); keyword sweeps of OpenAlex; full text of the closest papers where we could get it.

**Not found: a solver for the nonlinear relativistic Landau (Coulomb) equation in a basis of Jüttner x polynomials in the energy.**
But the basis and the structure are not ours, and the moment-method community is close. Honest summary:

| Piece | Who has it | Difference from ours |
|---|---|---|
| f = equilibrium x polynomials in E_p x irreducible tensors, orthogonal for e^{-E/T}, Gram-Schmidt; equations by projecting with the same polynomials (this *is* the Petrov-Galerkin pairing) | relativistic method of moments: Israel-Stewart; Denicol, Niemi, Molnar, Rischke (PRD 85, 2012); de Brito and Denicol (arXiv 2401.10098, 2024) | Boltzmann collisions (their convergence study: relaxation-time model); not Landau |
| linearised collision matrices in that basis, computed analytically | Wagner, Ambrus, Molnar (PRD 109, 2024) | Boltzmann, constant cross section, massless limit; linearised |
| nonlinear collision term, isotropic data, energy moments, reconstruction with Laguerre | Bazow, Denicol, Heinz, Martinez, Noronha (PRL 2016; PRD 2016, arXiv 1607.05245) | massless, constant cross section, isotropic only |
| linearised full Beliaev-Budker (relativistic Landau) operator by a moment method | Metens and Balescu (Phys. Fluids B 2, 1990) | linear transport theory; to read: which basis |
| linearised relativistic Landau, Galerkin in momentum, test basis u x trial basis | Kapper, Kasilov, Kernbichler, Aradi (NEO-2, Phys. Plasmas 2018; read) | linearised, drift-kinetic, basis in x = u/v_T (momentum, not energy), Legendre in pitch |
| Galerkin-Petrov, weight x Laguerre x harmonics, conservation by the test space | Gamba-Rjasanow 2018; Kitzler-Schöberl 2019; Hiemstra-Kessler-Abdelmalik 2026; Cai-Wang (Burnett spectral) | nonrelativistic Boltzmann |
| the same for Landau | Gamba and Gonzalez Hernandez; Rodrigo's relativistic draft (Gaussian and e^{-r} weights) | |
| rotations: factorisation, sparsity | Hanke-Torrilhon 2023; Rodrigo's extra notes (relativistic covariance) | |
| exact energy for nonlinear relativistic Landau | Shiroto-Sentoku (PRE 2019, finite differences, kernel modified); Hirvijoki (2019, finite elements); Daniel-Taitano-Chacon (CPC 2020) | local discretisations |
| relativistic operator in spherical harmonics, potentials | Braams-Karney 1987/1989 | |
| **spectral gap of the linearised relativistic Landau operator: proved** | **Lemou (MMAS 23, 2000), by Sobolev-Poincare**; spectrum: Luo-Yu (JSP 2016) | our 0.15672 is a number to compare, not a discovery |

Hirvijoki and Adams (Phys. Plasmas 24, 2017) write that exact energy conservation for the relativistic operator with a Galerkin method
"would require developing a completely new set of basis functions". The energy polynomials of the moment methods are such a set.

Not relevant after checking: DIPLODOCUS (Everett-Cotter 2026: piecewise "plateaux"); Juno et al. 2026 (relativistic DG Vlasov, no
collisions); Johnson-Hakim-Juno 2025 (projecting the Jüttner on a DG grid); relativistic Fokker-Planck *Brownian* models (Gavassino 2026,
Rizzi-Wolschin 2024: linear, not Landau); Blaizot-Liao-McLerran (small-angle gluon equation: Bose, massless).

**What may be new**, to say only after reading Metens-Balescu, de Brito-Denicol, Wagner-Ambrus-Molnar and Shiroto-Sentoku in full:
the moment/Galerkin-Petrov basis of relativistic kinetic theory used for the *nonlinear relativistic Landau* (Coulomb) operator, as a
high-order solver: the Coulomb singularity handled by quadrature, the nonlinear tensor computed at large K, the rotational sparsity,
and mass, momentum and energy conserved exactly with the true kernel. Wording to aim for, as for the layer potentials: "we have not
found this basis used for the relativistic Landau operator".

**To read:** Metens-Balescu 1990 (closest on the linear side); de Brito-Denicol 2024 and Denicol et al. 2012 (the basis, to credit);
Wagner-Ambrus-Molnar 2024; Hirvijoki-Adams 2017 (Rodrigo); Shiroto-Sentoku 2019; Lemou 2000 and Luo-Yu 2016 (the gap).

## The spectral gap (round data, theta = 1)

The slowest rate of the linearised operator is 0.15672 from K+1 = 20 to 120; the rates above it pile up near 0.184 (Coulomb: the
slowest rate goes to 0). Lemou (2000) proves that the linearised relativistic operator has a gap, so this is expected. What we add, at
most, is the number; compare with Lemou's bound and Luo-Yu's spectrum.

## Next steps

1. Read the papers above (Rodrigo can get the ones behind paywalls).
2. Momentum: data with l = 1 (the round code cannot do it).
3. The angular quadrature for l > 0; first the axisymmetric case (m = 0 only), then the general one.
4. Other temperatures; the gap for l > 0; compare with Lemou's bound and Luo and Yu.
5. Ask Strain whether he knows a spectral or Galerkin solver for the nonlinear relativistic Landau equation.

## Second search (2026-12-20, evening)

Web searches again, from new angles: spectral / Galerkin / Petrov-Galerkin + relativistic Landau, Beliaev-Budker, Jüttner, energy
polynomials; relativistic moment methods with a Landau or Fokker-Planck collision term; extensions of Hanke-Torrilhon; anisotropic
relaxation and entropy decay for relativistic Landau; 2025-2026 arXiv. **Nothing new that does what we do.** New items, all adjacent:
- Hiemstra, Kessler, Abdelmalik, arXiv 2605.28475 (May 2026): Wigner-Eckart factorisation of the *Boltzmann* operator, Laguerre x
  harmonics, validated on Maxwell molecules (already cited in the Coulomb paper). Companion: Kessler, Gieling, Hiemstra, Abdelmalik,
  arXiv 2608.29825 (Aug 2026), *polyatomic Boltzmann* (Borgnakke-Larsen). Neither relativistic nor Landau (abstracts read).
- arXiv 2505.12017: global regularity and decay estimates for the relativistic Landau equation (theory). To read for decay rates to
  compare with.
- de Brito-Denicol moment papers (2302.09097, 2401.10098), Kushwah-Denicol-de Brito 2511.14787 (two-component plasma MHD, 14
  moments): relaxation-time or Boltzmann collision terms, not Landau.
Also: the nonlinear relativistic Landau solvers we know of (NORSE; Daniel-Taitano-Chacon 0D-2P) work in two momentum coordinates
(p, pitch), i.e. axisymmetric data. We found no run of the nonlinear relativistic Landau equation for data with no symmetry axis
(all m), as the four blobs of experiments/juttner_blobs/. Wording, as before: "we have not found".
