# The two limits of the basis, in pictures

`plot.py` draws both figures (a few seconds) from the solver's own basis. Left column: in r = |p|. Right column: in the scaled momentum, with the limit dashed.

| | `cold.png`, θ → 0 | `hot.png`, θ → ∞ |
|---|---|---|
| scaled momentum | u = r/√θ | s = r/θ |
| energy x | u²/2 | s |
| equilibrium | θ^(3/2) w → (2π)^(-3/2) e^(-u²/2) | θ³ w → e^(-s)/(8π) |
| measure | u^(2l+2) e^(-u²/2) du | s^(2l+2) e^(-s) ds |
| polynomials | L_k^(l+1/2)(u²/2) | L_k^(2l+2)(s) |

In r there is no useful limit. The test functions converge at each fixed u or s, uniformly on bounded sets only; the trial functions converge uniformly.
`docs/notes/unified_limits.md` calls both scaled momenta v. The s here is not the s of the kernel.
