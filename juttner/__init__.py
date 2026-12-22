"""A Petrov-Galerkin spectral solver for the nonlinear relativistic Landau equation, with the Juttner distribution as the weight.

Docstrings cite equations by their LaTeX label:
  (note, eq:...)     docs/notes/juttner_note/note.tex
  (long, eq:...)     docs/notes/juttner_note/note_long.tex, the same scheme with the longer proofs
  (species, eq:...)  docs/notes/juttner_species/species.tex

Names, paper -> code:
  K + 1, L + 1                       n, L: the code counts functions (k < n, l < L), the paper gives the largest degrees
  theta, x, r, gamma                 theta, x, r (r_p, r_q -> rp, rq), Energy.E(r)
  P_k^(l), its recurrence            values(a, b, x), with (a, b) = X.rec[l] from orthonormal()
  phi, psi = w phi, Z                X.basis (phi and the gradients), X.Z
  Phi = Lambda S, rho, tau           round.kernel_scalars (rho, rho tau, Lambda), used by round.kernel, layers.layer, check.node
  Q_isr                              X.Q, X.T: the (s, r)-symmetric part of T = Jp - Jq
  P^{ab}, R^{ba}                     Jp, Jq = species.halves(X_a, X_b); one species: Jp = P^{aa}, Jq = R^{aa}. The letter P is the polynomials in the code
  A, G                               X.A, X.G of full.FullOperator
Units: juttner/units.py."""
