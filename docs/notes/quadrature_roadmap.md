# Roadmap: understanding the quadrature

For Rodrigo, to pick up when there is time (written 2026-12-24). Goal: understand the relativistic quadrature through the Coulomb one, which has
the same structure and cleaner formulas.

**In one sentence.** Rotations reduce the six integrals to two radii and one angle; tanh-sinh absorbs the singularity in the angle; it leaves a kink
at equal radii, where the radial integral is split.

**Where we are (2026-12-25).** Section 1 is done. The lesson note, `docs/notes/quadrature_lesson/lesson.tex`, has it, and also the relativistic algorithm in
four steps: the sphere of e′ down to one angle, the angle numerically, the sphere of e exactly, the radii split at the kink. The quadrature section of the
Jüttner note follows the same steps.

**Section 2, the matrix kernel: the main idea is done (2026-12-26).** For each degree l ≥ 1 and pair of radii the kernel is a 2×2 matrix on (red, blue) and one
number on green: five one-dimensional integrals over c = e·e′. The table for any kernel, with its proof, is Theorem "The five numbers" in the lesson note;
`quadrature_lesson/check_table.py` checks it (direct integral over the sphere, and `juttner/layers.py`). Names: red = radial Y e, blue = gradient ∇_S Y,
green = X. V = blue − (l+1) red and W = blue + l red; in V, W the Coulomb matrix is triangular.

**Start here:** why V and W (written in the lesson note, not yet worked through). Rodrigo knows Landau = 2 Laplace − Stokes. The open question: put W for l = 1, the
constant field z, into the Laplace kernel; what comes out? Then read steps 1 to 3 of `coulomb_landau/paper/sections/quadrature.tex` together and recognize the pieces.

Of "Done when", the singularity and the kink are explained. Conservation against accuracy is still open.

## 1. Warm-up by hand: a scalar kernel

Write **p** = r_p **e**, **q** = r_q **e′**, c = **e**·**e′**. Replace the matrix kernel by 1/|**p** − **q**|.

- [x] **l = 0.** With **p** fixed,

      ∫ de′ / |p − q| = 2π ∫_{-1}^{1} dc / sqrt(r_p² + r_q² − 2 r_p r_q c)
                      = (2π / (r_p r_q)) [ (r_p + r_q) − |r_p − r_q| ] = 4π / max(r_p, r_q)

  The kink is |r_p − r_q|. It comes from the end point c = 1, where the singularity was.
- [x] **l = 1.** The same with Y_1(e′) inside. Take e = e_z and Y = cos(angle). The answer should be (4π/3) (r_< / r_>²) Y_1(e).
- [x] **Any l** (r_< and r_> are the smaller and the larger radius):

      ∫ Y_l(e′) / |p − q| de′ = 4π/(2l+1) · r_<^l / r_>^(l+1) · Y_l(e)

What to see in it:
1. **Rotations:** Y_l goes in, Y_l comes out, times a number. Only the rotation symmetry of the kernel is needed.
2. **No singularity:** the number is finite, also at r_p = r_q.
3. **The kink:** one formula for r_p < r_q, another for r_p > r_q. They agree at r_p = r_q and their slopes do not.

For another kernel k(s), s = 1 − c, the number is 2π ∫_0^2 k(s) P_l(1 − s) ds. This is what the relativistic code does, with tanh-sinh.

## 2. The Coulomb quadrature (repo `coulomb_landau`)

- [ ] `paper/sections/quadrature.tex`, steps 1 to 3: about a page.
- [ ] `paper/sections/appendix.tex`, "The angular integrals" and "Potentials on the sphere". Do not memorize the powers of ρ = r_p/r_q. Notice that there
  are two cases and that they agree at ρ = 1.

The new point: the kernel is a matrix, so it acts on vector fields. Each degree has three fields, V, W and X, instead of one Y_l, and the number becomes a
small matrix. The numbers are known because, with **u** = **p** − **q**, Landau = 2 Laplace − Stokes:
I/|u| − uuᵀ/|u|³ = 2 I/|u| − (I/|u| + uuᵀ/|u|³).

Skip at first: the polar coordinates (only for Coulomb) and the assembly (bookkeeping).

## 3. The relativistic quadrature (this repo)

- [ ] `docs/notes/juttner_note/note.tex`, section "Quadrature": the summary, one page.
- [ ] `paper/main.tex`, "The angular integrals are one-dimensional", then "The radial integrals". Later, "The two halves".

What changes from Coulomb:

| Step | Coulomb | Relativistic |
|---|---|---|
| Direction of q | V, W, X | same |
| Its coefficients | closed form | computed: the integral in s (σ in the note), tanh-sinh |
| X | coefficient 0 | coefficient not 0 |
| Kink at r_p = r_q | split | same |
| Radii | polar; the R integral is exact | x_p and x_q; neither is exact |

Why there is no closed form from Laplace and Stokes: the relativistic kernel is not a function of p − q, and γ introduces a scale (mc).

## Later: one description of all the quadratures (parked, 2026-12-26)

Not before sections 2 and 3 are done. Rodrigo hopes to condense all the quadratures and describe them together: Coulomb Landau, relativistic Landau, and the
massless Boltzmann operator of the repo `rel_boltz` (`exact/README.md`). Rotations always leave two radii and one angle; the kernel decides whether tanh-sinh and
the split are needed. Written down in the last section of the lesson note, with `quadrature_lesson/kink_test.py`. Related: `unified_limits.md`.

- [ ] Check the Boltzmann derivation by hand.
- [ ] Not tested: the gain term with mass, and a cross section that depends on the scattering angle.

## Done when

You can explain without notes: where the singularity goes, why there is a kink, and why good conservation says nothing about the accuracy of the quadrature.
