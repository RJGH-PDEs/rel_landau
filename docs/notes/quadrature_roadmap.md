# Roadmap: understanding the quadrature

For Rodrigo (redesigned 2026-12-26; the plan before it, Coulomb first, is in the git history of this file).

**Goal:** Rodrigo can explain the full relativistic quadrature without notes, and the little note contains all of it. The relativistic quadrature comes
first, as it is in the note. Coulomb is a comparison at the end.

**In one sentence.** Rotations reduce the six integrals to two radii and one angle; tanh-sinh absorbs the singularity in the angle; it leaves a kink
at equal radii, where the radial integral is split.

**Start here:** piece 1.

## Three places, one direction

- **Scratch note**, `quadrature_lesson/lesson.tex`: examples, pictures, dead ends, long versions. It can be messy.
- **Little note**, `juttner_note/note.tex`, section "Quadrature": only what is final, short, and in words Rodrigo would use.
- **Code:** a formula is checked against the solver before it enters the little note (`experiments/juttner_table/` has the quadrature as the note describes it).

## The loop, for each piece

1. Rodrigo explains it from memory. Where he hesitates is what we work on.
2. We work it out in the scratch note, with one small example.
3. We check it against the code, if it is a formula.
4. One or a few sentences go into the little note. Commit, and push when he says so.

## The pieces, in order

- [ ] **1. The whole map.** Six integrals become one angle and two radii. Say the four steps in five sentences.
- [ ] **2. Step 1, from memory.** The picture cᵀ · L · P · b: project b on the vector harmonics (P), apply the five numbers (L, block diagonal), dot with
  what depends on p (c). Decide if the picture goes in the note.
- [ ] **3. Step 2, the angle.** Why the singularity is harmless, what tanh-sinh does, why the code stores 1 − z. Add the number of nodes to the note.
- [ ] **4. Step 3, the second sphere.** It is the dot product with c. Why the rule is exact, and with how many nodes.
- [ ] **5. Step 4, the radii.** Where the kink comes from, the split, the three Gauss rules. Add the number of nodes.
- [ ] **6. Assembly of J^p.** One harmonic, one formula. Written and checked in `juttner_note/assembly_detail.tex`.
- [ ] **7. Assembly of J^q.** The same with five terms for each direction (m = 0). Also in `assembly_detail.tex`.
- [ ] **8. Accuracy.** Why good conservation says nothing about it, and a short table that measures it.
- [ ] **9. Coulomb as a check.** What becomes a closed form, and why V and W.
  - Question to start with: put W for l = 1, the constant field z, into the Laplace kernel. What comes out?
  - Read steps 1 to 3 of `coulomb_landau/paper/sections/quadrature.tex` and recognize the pieces.

What changes from Coulomb to relativistic, for piece 9:

| Step | Coulomb | Relativistic |
|---|---|---|
| Direction of q | three fields for each harmonic | same |
| The five numbers | closed form (Landau = 2 Laplace − Stokes) | computed: the integral over z, tanh-sinh |
| X | coefficient 0 | coefficient not 0 |
| Kink at r_p = r_q | split | same |
| Radii | polar; the R integral is exact | x_p and x_q; neither is exact |

There is no such closed form for the relativistic kernel because it is not a function of p − q, and γ introduces a scale (mc).

## To decide

Pieces 6 to 8 make the little note longer. Suggestion: J^p in the text, J^q in an appendix, the accuracy table in the paper.

## Also open

- The reference for Proposition 2 of the little note (Freeden–Schreiner), when the book arrives.
- Parked: one description of all the quadratures, with the massless Boltzmann operator of the repo `rel_boltz` (`exact/README.md`). Last section of the lesson
  note, `quadrature_lesson/kink_test.py`, and `unified_limits.md`. Still to do there: check the Boltzmann derivation by hand; test the gain term with
  mass, and a cross section that depends on the scattering angle.

## Done

- [x] Warm-up with the scalar kernel 1/|p − q|, by hand: l = 0 (4π / max(r_p, r_q), the kink), l = 1, and any l (Funk–Hecke). Lesson note.
- [x] The three fields, and the five numbers for any kernel, with proof and check. Lesson note, and Proposition 2 and Appendix A of the little note.
- [x] Step 1 of the little note reviewed (2026-12-26): what b is, how it is expanded, why the sum is finite, which degrees matter.

**Done when** Rodrigo can explain the four steps on a whiteboard, and every line of the note's quadrature section is one he could defend.
