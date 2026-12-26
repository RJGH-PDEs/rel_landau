# Literature and attribution

> **Status:** session 4, 2026-12-22. The table is complete except for the sources in "Still to read". The novelty paragraph **waits for Rodrigo's approval**.
> Massless Landau is parked (`docs/notes/unified_limits.md`) and not covered here.

"Not found" means not found by the searches at the end, not that it does not exist. PDFs are in `papers/` (local, gitignored), named by arXiv number.

**Checked:** *read* (the part named), *abstract*, *searched* (the text searched for the point in question, not read through),
*via X* (known only through X), *details* (only the bibliographic details, on Crossref).

## What the review changed

1. **A nonlinear relativistic Landau solver on a full 3D momentum grid exists: Shiroto and Sentoku (2019).** 128³ points, two drifting Jüttners, mass,
   momentum and energy conserved to rounding. `juttner_proposal.md` said that the known solvers all use (p, pitch): wrong. **Do not claim the first 3D solver, nor the first exactly conservative one.**
2. **PETSc has the 3D relativistic kernel too** (`LandauTensor3DRelativistic`, finite elements, option `-dm_landau_use_relativistic_corrections`), with Hirvijoki's
   trick for the energy. We found no paper with results from it; Adams et al. only say that the 3V model "is required for extension to relativistic regimes".
3. **What those two do not have is the unmodified kernel.** Both conserve energy by changing the arguments of the kernel (a discrete velocity in place of p/γ). Ours
   conserves because γ is a test function. This is the difference to state.
4. **The basis is known.** Energy polynomials times irreducible tensors, orthogonal for the Jüttner weight, by Gram-Schmidt: Denicol et al. (2012). Ours is that basis, up to the measure (below).
   **It was also used before with this operator, linearised: Metens and Balescu (1990).** So the claim is for the *nonlinear* operator only.
5. The density theorem (audit, item 4) has a citation. The original Beliaev-Budker paper is still unread (audit, item 1).

## Ingredients

| Ingredient | Source | Checked | What is ours |
|---|---|---|---|
| The equation | Beliaev, Budker, Dokl. Akad. Nauk SSSR 107 (1956) 807-810; English: Sov. Phys. Dokl. 1 (1956) 218-222 | via Strain-Taskovic (ref. [4]) and Adams et al. | nothing |
| Kernel as Λ S with ρ, τ; its null space | Strain, Taskovic, J. Funct. Anal. 277 (2019) 1139, arXiv:1806.08720 | read: eqs. (1)-(16), (25)-(32) (session 2) | nothing; the form of ρ without cancellation is elementary |
| Weak form; invariants vanish through Φu = 0 | standard; for this kernel Hirvijoki, Adams, Phys. Plasmas 24 (2017) 032121, eq. (11) | read: the relativistic passages | nothing |
| Petrov-Galerkin: trial = weight × test, invariants as test functions | Gamba, Rjasanow, J. Comput. Phys. 366 (2018) 341 | details; content from our notes | nothing |
| The same for relativistic Landau, general weight | González Hernández, Gamba, Huang (manuscript) | our own | earlier work of Rodrigo |
| Polynomials in the energy × irreducible tensors, orthogonal for the Jüttner weight | Denicol, Niemi, Molnár, Rischke, Phys. Rev. D 85 (2012) 114047 (erratum 91, 039902), arXiv:1202.4551; de Brito, Denicol, Phys. Rev. D 110 (2024) 036017, arXiv:2401.10098, eqs. (4)-(15) | searched; read: secs. I to IV | using it as the Petrov-Galerkin basis of the nonlinear *Landau* operator |
| The same kind of basis with the *linearised* relativistic Landau operator | Metens, Balescu, Phys. Fluids B 2 (1990) 2076, eqs. (73)-(82), app. A | read: secs. I, II, IV, V, VIII, app. A, C | the nonlinear operator, any number of functions, a numerical method |
| Orthogonal polynomials for the Jüttner weight in plasma physics | Suzuki, arXiv:0806.0898 (2008), app. B: polynomials in p_z, not in γ; collisionless equilibria; tends to Hermite when cold | read: sec. II in part, app. B in part | nothing |
| Change of variables x = (γ−1)/θ | implicit in "polynomials in the energy", above | as above | saying that it is what puts γ in the test space of *this* scheme |
| Identity mass matrix by orthogonality for W, not W² | Lu, Shi, Phys. Rev. C 113 (2026) 034917, arXiv:2507.14243, eqs. (14)-(16): massless Boltzmann, trial and dual functions | read: around eq. (14); the rest from `rel_boltz/docs/prior_work.md` | nothing |
| Completeness: polynomials dense in L²(μ) if μ is determinate (M. Riesz) | Akhiezer, *The Classical Moment Problem*, pp. 42-49, as quoted by Berg, Christensen, Ann. Inst. Fourier 31(3) (1981) 99-114, introduction | read: the introduction of Berg-Christensen | nothing |
| Exponential moment ⇒ determinate (Cramér) | survey: Lin, J. Stat. Distrib. Appl. 4 (2017) 5, arXiv:1703.01027 | search summary, details | nothing |
| Recurrences by Lanczos (Stieltjes) on a discretised measure | Gautschi, SIAM J. Sci. Stat. Comput. 3 (1982) 289; Gragg, Harrod, Numer. Math. 44 (1984) 317 | details | nothing |
| Gauss-Laguerre nodes | Golub, Welsch, Math. Comp. 23 (1969) 221 | details | nothing |
| tanh-sinh for the 1/\|p−q\| singularity | Takahasi, Mori, Publ. RIMS 9 (1974) 721 (Crossref: 1973) | details | its use here |
| Splitting the radial integral at the kink | standard; Coulomb paper, step 3. Related, for Boltzmann (kernel u^γ, u the relative speed; not smooth at u = 0): Hiemstra, Keßler, Abdelmalik integrate over v > w only because the cross section is not analytic across v = w (sec. 4.3, 4.3.1), the closest to ours; their Duffy split (sec. 4.3.2) is another one, for the cone in the radial and angular variables together | read: sec. 4.3 | the substitution x_q = x_p u² (elementary) |
| Q = A·G, only m = 0 computed, selection rules | Hanke, Torrilhon, J. Sci. Comput. 95 (2023) 78, eqs. (32)-(35); Hiemstra, Keßler, Abdelmalik, J. Comput. Phys. (2026) 115683, arXiv:2605.28475; earlier Kumar, Aust. J. Phys. 20 (1967) 205; Massot, J. Math. Phys. 17 (1976) 1392 | read (Coulomb project); searched; the last two via Hiemstra et al. | that it holds for this kernel, by equivariance |
| Zeroing the rows of the invariants | Hiemstra et al., sec. 4.4 | searched | nothing |
| V, W, X harmonics and layer operators on the sphere | Hill, Am. J. Phys. 22 (1954) 211; Corona, Veerapaneni, J. Comput. Phys. 362 (2018) 327, arXiv:1707.06551, eqs. (3.6)-(3.8), Thm. 2 | details; read: secs. 3.1, 3.2 | |
| Landau tensor from them | the Coulomb paper, appendix | our own | earlier work of ours |
| **The same reduction for a kernel that is not a function of p − q: 3×3 matrix per degree, X decoupled by parity, coefficients as 1D integrals at the pole** | the argument is Schur's lemma, as in Hanke-Torrilhon (Lemma 9.6). For this kernel: **not found**. For general kernels, vector and tensor Funk-Hecke formulas: Freeden, Schreiner, *Spherical Functions of Mathematical Geosciences* (Springer, 2009), doi:10.1007/978-3-540-85112-7, chs. 5, 6 | two searches; a third on 2026-12-26; of the book only the introduction (publisher's excerpt) | **`layers.py`.** Present it as an application of a standard argument. X is *not* a relativistic novelty: Stokes has S[X] ≠ 0 (eq. 3.8); it is Coulomb Landau that lacks it |
| Relativistic operator in spherical harmonics, nonlinear | potentials: Braams, Karney, PRL 59 (1987) 1817 and Phys. Fluids B 1 (1989) 1355; all nonlinear terms: Shkarofsky, Phys. Plasmas 4 (1997) 2464 | details; searched; abstract | a different route: tensor in a basis, no potentials |
| ETDRK4 | Cox, Matthews, J. Comput. Phys. 176 (2002) 430; Kassam, Trefethen, SIAM J. Sci. Comput. 26 (2005) 1214 | details | nothing |
| Integrating factor | Lawson, SIAM J. Numer. Anal. 4 (1967) 372 | via the Coulomb paper | nothing |
| Spectral gap of the linearised operator | Lemou, Math. Methods Appl. Sci. 23 (2000) 1093; spectrum: Luo, Yu, J. Stat. Phys. 163 (2016) 914 | abstract; via a search summary | the number 0.15672 at θ = 1, not the gap |
| Four blobs | Pennie, Gamba, arXiv:1910.03110 | read in part (Coulomb project) | the relativistic version |
| Jüttner distribution | Jüttner, Ann. Phys. 339 (1911) 856 | details | nothing |

**Denicol's basis and ours.** They orthogonalise for dK = d³k/k⁰, we for d³p: the weights differ by a factor γ. The spaces are the same for each degree in γ and each l; the polynomials
differ. Their "equations of motion for the moments" are the same pairing as our Petrov-Galerkin scheme. The convergence study of de Brito and Denicol is massless, in Bjorken flow, with relaxation-time collisions.

**Metens and Balescu in detail.** They expand f = f0 (1 + χ), f0 a Jüttner, in H = S_q^(n)(ξ) × (irreducible tensor of rank q in the momentum), with ξ the energy over T and S_q^(n) a polynomial of
degree n ("relativistic Sonine polynomial"), orthonormal for f0 d³p/p⁰ by Gram-Schmidt: the measure of Denicol, so the same spaces as ours. The operator is Beliaev-Budker, complete for electron-electron
collisions; electron-ion collisions use the Landau kernel with heavy ions. Linear transport only, 14 moments (at most 3 scalar, 2 vector, 1 tensor function). The electron-electron matrix elements are
in closed form with Bessel functions, eqs. (95), (96), (98): our linearised operator reproduces them (`paper/audit.md`, item 6, `closed_forms`).

## Solvers for the nonlinear relativistic Landau equation

| Solver | Momentum | Method | Conservation | Checked |
|---|---|---|---|---|
| CQL3D (Petrov, Harvey, PPCF 58 (2016) 115001), TASK/FP | 2D, first few Legendre modes | grid | yes, according to NORSE; no, according to Daniel et al. | via NORSE, sec. 1, and Daniel et al. |
| NORSE: Stahl et al., CPC 212 (2017) 269, arXiv:1608.02742 | 2D (p, pitch) | finite differences + Legendre, potentials | not exact | searched |
| **Shiroto, Sentoku, PRE 99 (2019) 053309, arXiv:1902.07866** | **3D, 128³** | finite differences | **mass, momentum, energy to rounding; modified kernel** | read in full |
| Hirvijoki, arXiv:1903.07403 (2019) | general | finite elements; no numerics | the same trick, by hand | read in full |
| Daniel, Taitano, Chacón, CPC 254 (2020) 107361, arXiv:1902.10241 | 2D, axisymmetric | finite differences, implicit, potentials; positive | by nonlinear constraints | read: secs. 1 to 3.5, 6 |
| PETSc `DMPlexLandau` (Adams et al., SIAM J. Sci. Comput. (2025), arXiv:2209.03228) | 3D | finite elements; relativistic kernel as an option | energy trick available | read: the code (`land_tensors.h`, `plexland.c`, main branch); the paper searched |
| ours | 3D, all l and m | spectral, Petrov-Galerkin | by the test functions, **kernel unmodified**; w an exact steady state | |

**Shiroto and Sentoku in detail.** Particles at rest and antiparticles drifting with v = (0.2, 0.2, 0.2)c, θ = 0.01, unlike collisions only, explicit Euler, about 250 steps. The two beams have
a common axis, (1, 1, 1), so *the data* are axisymmetric although the grid does not use it (our reading; they do not say it). They do not guarantee positivity or the H-theorem, and do not
discuss whether a Jüttner is an exact steady state. We do not guarantee positivity either: say so.

**The sentence of Hirvijoki and Adams** ("a completely new set of basis functions") is about finite elements and discontinuous Galerkin with piecewise polynomials, and **Hirvijoki (2019)
withdrew the conclusion**: linear elements suffice if the kernel is modified. If the note quotes the first, it must cite the second in the same breath.

## Novelty paragraph (proposal, for Rodrigo to approve)

> Conservative solvers for the nonlinear relativistic Landau equation exist on grids, in two [Daniel et al.] and in three [Shiroto and Sentoku] momentum dimensions, and have been
> formulated for finite elements [Hirvijoki]. They conserve energy by nonlinear constraints or by modifying the collision kernel at the discrete level. Expansions in polynomials of the energy, orthogonal with
> respect to the Jüttner distribution, are classical in the relativistic method of moments [Denicol et al.; de Brito and Denicol], where they are used with Boltzmann or relaxation-time
> collision terms; Metens and Balescu used such a basis with the linearised relativistic Landau operator, to compute transport coefficients with 14 moments. Here we use one in a Petrov-Galerkin method for the
> nonlinear operator. Since 1, **p** and γ are then test functions, mass, momentum and energy are
> conserved with the unmodified kernel, and the Jüttner distribution is an exact steady state. We have not found this basis used for the nonlinear relativistic Landau operator before.

For the paper with the numerics, one more sentence: *"We reduce the angular integrals, for a kernel that is not a function of p − q, to one-dimensional ones with vector spherical harmonics; we have not found this
reduction for the relativistic kernel."*

**May be said, with "we have not found":** the basis for the *nonlinear* operator (always with this word); the reduction in `layers.py`; runs with data that have no symmetry axis (the four blobs).

**Do not say:** first 3D solver; first exactly conservative solver; new basis; new factorisation; new spectral gap; that energy conservation was an open problem.

## Still to read (Rodrigo: library access)

1. ~~Metens, Balescu (1990)~~: read on 2026-12-22, see "Metens and Balescu in detail". Still open from that search: a search summary of Pike and Rose (PRE 93 (2016) 053208) says
   "Hermite polynomials"; not verified, the PDF did not download. Their abstract (read 2026-12-23) says that they solve the *linearised* equation numerically, for transport coefficients: no conflict with the claim. The paper itself is still not read.
2. Beliaev and Budker (1956): the original, for audit item 1.
3. Shkarofsky (1997): to cite for the nonlinear harmonics; no risk seen in the abstract.
4. Lifshitz and Pitaevskii, *Physical Kinetics*: the relativistic collision integral.
5. Akhiezer, pp. 42-49, to cite the theorem from the book itself.
6. Denicol and Rischke, *Microscopic Foundations of Relativistic Fluid Dynamics* (Springer, 2021), doi:10.1007/978-3-030-82077-0: derivations of the basis.
7. Freeden and Schreiner (2009), chs. 5 and 6 (vector and tensor Funk-Hecke formulas): is Theorem "The five numbers" of `notes/quadrature_lesson/lesson.tex` (the kernel on
   Y e, ∇_S Y, X as five integrals over c, for any kernel with the two symmetries) there, and under which number? Also Freeden, Gervens, Schreiner, *Constructive Approximation on the Sphere* (1998). Found
   through Aluie, arXiv:1808.03323, who uses "their generalization of the Funk-Hecke theorem to vectors and tensors". Until then, do not claim the table as new.
   Search for open sources, 2026-12-26: Lemma 2.4 of Sun, Huang, Sun, arXiv:2605.05610 (read: secs. 2.4, 3) is the addition formula for ∇_S Y and X with P', P''; traced against the kernel it gives two of the
   five integrals (checked by hand and numerically). Balandin, Math. Methods Appl. Sci. 44 (2021) 11124, doi:10.1002/mma.7475, "Funk-Hecke type relations ... vector spherical wave functions" (abstract only).
   Kazantsev, Kardakov, J. Appl. Ind. Math. 13 (2019) 480, doi:10.1134/S1990478919030098: said to state vector Funk-Hecke formulas for a scalar kernel (search summary, not read). The full table: **not found**.
   The Kaiserslautern repository (KLUEDO: theses of C. Mayer and T. Maier; Freeden, Gutting 2008) is limited to their campus for now.

Theory to cite if needed: Strain, Guo, Comm. Math. Phys. 251 (2004) 263 (details); Strain, Wang, Quart. Appl. Math. 78 (2020) 107 (details); Henderson, Snelson, Tarfulea, Taskovic, arXiv:2505.12017 (read: introduction).

## Proposed changes to `note.tex` (not made)

- Introduction: say that the existing schemes modify the kernel, and cite Hirvijoki (2019) next to Hirvijoki and Adams (2017).
- "The radial polynomials": cite Lu and Shi for the identity mass matrix (audit, F4).
- Say that Denicol's measure has the extra factor 1/γ.
- Introduction, "used there for Boltzmann-type collision terms": add Metens and Balescu (1990), who used it with the linearised relativistic Landau operator.

## How the search was done (2026-12-22)

- 17 web searches: spectral or Galerkin methods for this operator, 3D and non-axisymmetric solvers, moment methods with Landau collisions, Jüttner polynomials, vector harmonics for general kernels, PETSc, theses, follow-ups of
  Shiroto, and single references.
- OpenAlex: 309 distinct works citing 13 papers (Shiroto-Sentoku, Daniel et al., Metens-Balescu, Strain-Taskovic, Hirvijoki-Adams, NORSE, Braams-Karney 1987 and 1989, Pike-Rose, de Brito-Denicol, Luo-Yu, Hanke-Torrilhon,
  Gamba-Rjasanow), filtered by keywords in title and abstract; for Shiroto-Sentoku, Daniel et al. and Metens-Balescu every title read. OpenAlex returned a few works fewer than it counts, and lacks some abstracts.
- Earlier searches: `docs/history/juttner_proposal.md` (2026-12-20). **Not searched:** MathSciNet, zbMATH, conference talks, Russian literature. Ask Strain or Taskovic before submitting.

## Second search, for the claim only (2026-12-23)

The claim: this basis has not been used for the *nonlinear* relativistic Landau operator. **Nothing found against it.** The closest works each miss one ingredient:

| Work | Nonlinear | Relativistic | Landau operator | Basis like ours |
|---|---|---|---|---|
| Metens, Balescu (1990) | **no** | yes | yes | yes |
| Lu, Shi, arXiv:2507.14243 | yes | yes, massive particles too | **no**: short-range Boltzmann | massless one only, L_n^(2l+2) |
| NORSE; Shiroto, Sentoku; Daniel et al. | yes | yes | yes | **no**: grids |
| Ji, Held, "Full Coulomb collision operator in the moment expansion" (search summary) | yes | **no** | yes | the classical one |

Lu and Shi are the ones to watch: a Landau term with a Jüttner basis would be a natural next step for them.

- 6 web searches: four on the claim (spectral Galerkin, moment expansions, recent Fokker-Planck solvers, small-angle quark-gluon kinetics), two on Pike and Rose.
- 9 arXiv API queries, which match abstracts only: relativistic with Landau, Fokker-Planck, collision operator, Coulomb collisions, Boltzmann; Beliaev-Budker or Braams-Karney; Jüttner; small-angle gluons. Titles read.
- Opened: Wang et al., arXiv:2612.04933 (Legendre-Laguerre, exact invariants): linearised, and the word "relativistic" does not appear.
- Same gaps as before: MathSciNet, zbMATH, conference talks, Russian literature.
- For the limits of the basis in θ: Kuang and Tang, arXiv:1705.03990, sec. 5.3, see `docs/notes/unified_limits.md`.
