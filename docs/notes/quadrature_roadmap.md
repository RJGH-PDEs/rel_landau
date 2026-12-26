# Roadmap: understanding the quadrature

For Rodrigo, to pick up when there is time (written 2026-12-24). Goal: understand the relativistic quadrature through the Coulomb one, which has
the same structure and cleaner formulas.

**In one sentence.** Rotations reduce the six integrals to two radii and one angle; tanh-sinh absorbs the singularity in the angle; it leaves a kink
at equal radii, where the radial integral is split.

**Where we are (2026-12-25).** Section 1 is done. The lesson note, `docs/notes/quadrature_lesson/lesson.tex`, has it, and also the relativistic algorithm in
four steps: the sphere of e′ down to one angle, the angle numerically, the sphere of e exactly, the radii split at the kink. The quadrature section of the
Jüttner note follows the same steps.

**Section 2, the matrix kernel: in progress, not done.** The sentences to understand are in Step 1 of the lesson note: "acts on the vector spherical harmonics
of each degree through a small matrix of coefficients", which depends on the degree and the radii but not on m.

Clear so far: one Y gives three vector fields, red Y e, blue ∇_S Y and green e × ∇_S Y (pictures: `quadrature_lesson/fields_slice.png`, `fields_three.png`,
each with its script). Real names: radial (red), gradient (blue), surface curl or X (green). For l = 0 only e survives, and the kernel gives c e. Rotations keep the
output within the three fields of the same Y, and mirrors keep X apart. The unit that replaces "Y with its number λ_l" is the pair (radial, gradient) with a 2×2
matrix, plus X with one number. All this is in the lesson note, section "Vector fields".

**Start here: why red goes in and red + blue comes out.** Rodrigo is starting to see it and wants to come back to it.
1. The two-point version: at e = (1,0,0), the red vectors of the neighbours 45° north and south add up to (0,0,1), which is blue there. This one helped.
2. The simple kernel k(c) I, c = e·e′, on the red field of Y = e·z. Splitting e′ = cos α e + sin α n(φ) gives four terms; the two with a single n vanish
   over φ. Result: a (e·z) e + b (z − (z·e) e) = a red + b blue, with a = 2π ∫ k c² dc and b = π ∫ k (1 − c²) dc. The four terms at once were too much:
   go slower.
3. Then blue in, and green in (the mirror argument: green does not mix with the other two), so 5 numbers per degree and pair of radii.
4. Only then V and W, which are combinations of red and blue, and X, which is green.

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

## Done when

You can explain without notes: where the singularity goes, why there is a kink, and why good conservation says nothing about the accuracy of the quadrature.
