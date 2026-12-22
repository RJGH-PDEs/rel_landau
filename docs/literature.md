# Literature and attribution

> **Status:** seed for session 4, 2026-12-22. Only a reading list so far. Session 4 turns it into a table: ingredient → source → where it was
> checked → what is ours, plus a novelty paragraph for Rodrigo to approve (list of ingredients: session 4 of the clean-up plan).

Start also from: `docs/history/juttner_proposal.md` (searches of 2026-12-20 and the closest papers), `docs/notes/juttner_note/note.bib` (three entries
marked "TODO verify"), `docs/notes/unified_limits.md` (massless Landau, prior work on the two limits; parked), and in the sibling repos
`coulomb_landau/docs/details/literature.md` and `rel_boltz/docs/prior_work.md`.

**Checked:** *read* (the part named), *found* (title and authors confirmed online), *listed* (taken from our files or from a reference list).

| Reference | For | Checked |
|---|---|---|
| Beliaev, Budker, Dokl. Akad. Nauk SSSR 107 (1956) 807 | the equation | listed; **open in the audit, item 1** |
| Lifshitz, Pitaevskii, *Physical Kinetics* | the equation; the massless kernel | listed |
| Braams, Karney, PRL 59 (1987) 1817, arXiv:physics/0501067 | differential form, potentials | found |
| Braams, Karney, Phys. Fluids B 1 (1989) 1355, arXiv:plasm-ph/9502001 | the same, spherical harmonics | found |
| Strain, Taskovic, J. Funct. Anal. 277 (2019), arXiv:1806.08720 | the kernel as we write it, its eigenvalues | read: eqs. (1)-(16), (25)-(32), in the arXiv version |
| Strain, Wang, Quart. Appl. Math. 78 (2020) 107 | uniqueness of bounded solutions | found |
| Lemou, Math. Methods Appl. Sci. 23 (2000) 1093 | linearised operator, spectral gap | listed |
| Luo, Yu, J. Stat. Phys. 163 (2016) 914 | spectrum of the linearised operator | listed |
| Strain, Guo, Comm. Math. Phys. 251 (2004) 263 | stability of the relativistic Maxwellian | listed |
| arXiv:2505.12017 (2025) | regularity and decay, space-dependent | found |
| Daniel, Taitano, Chacon, CPC 254 (2020) 107361, arXiv:1902.10241 | closest solver, 0D-2P | found |
| Stahl et al., NORSE, CPC 212 (2017) 269, arXiv:1608.02742 | nonlinear solver, finite differences | found |
| Shiroto, Sentoku, PRE 99 (2019) 053309 | structure-preserving solver | listed; one search did not find it |
| Hirvijoki, arXiv:1903.07403 (2019) | conservative finite elements | listed |
| Hirvijoki, Adams, Phys. Plasmas 24 (2017) | "a completely new set of basis functions" would be needed | listed |
| Metens, Balescu, Phys. Fluids B 2 (1990) | moment method, linearised Beliaev-Budker: **closest on the linear side** | listed |
| de Brito, Denicol, arXiv:2401.10098 (2024) | energy polynomials; massless limit is Laguerre (footnote 5) | read: around eqs. (10)-(13) |
| Denicol, Rischke, *Microscopic Foundations of Relativistic Fluid Dynamics* (Springer, 2021) | the same basis, derivations | listed |
| Lu, Shi, arXiv:2507.14243 | identity mass matrix, relativistic Boltzmann | listed (`rel_boltz`) |

**Open from the audit:** a reference for the density of polynomials in L² of a measure with an exponential moment (item 4); Lu and Shi to be cited where
the mass matrix is introduced (F4).

**Closest risks to the novelty claim, to read in full first:** Metens-Balescu; de Brito-Denicol; Shiroto-Sentoku; Daniel-Taitano-Chacon.
