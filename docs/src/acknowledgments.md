# Acknowledgments

POUNCE's nonlinear-programming core is a Rust port of
[Ipopt](https://github.com/coin-or/Ipopt), the interior-point nonlinear
programming solver by Andreas Wächter, Lorenz T. Biegler, and the COIN-OR
community. Its algorithm, console output, and option semantics are modeled
directly on that codebase, which is released under the EPL-2.0.

It is a sibling of [ripopt](https://github.com/jkitchin/ripopt), an
earlier memory-safe interior-point NLP optimizer in Rust by the same
author (DOI
[10.5281/zenodo.19542664](https://doi.org/10.5281/zenodo.19542664)).

## Convex solver inspiration

The specialized convex conic solver (`pounce-convex`; see
[Convex Solver](convex-solver.md)) is a pure-Rust port of ideas — not a
wrapper — from two reference projects, gratefully acknowledged:

- [**Clarabel**](https://github.com/oxfordcontrol/Clarabel.rs) by Paul
  Goulart and Yuwen Chen (University of Oxford). POUNCE's
  homogeneous-free conic interior-point design — a quadratic objective
  handled directly over a product of symmetric cones, with
  Nesterov–Todd scaling for the second-order cone and a
  diagonal-plus-rank-1 sparse KKT representation — follows Clarabel's
  approach. Clarabel is itself a pure-Rust solver; POUNCE shares the
  spirit but is an independent implementation.
- [**PaPILO**](https://github.com/scipopt/papilo), the presolving
  library of [**SCIP**](https://www.scipopt.org/) (the Zuse Institute
  Berlin optimization suite). POUNCE's transaction-stack presolve with
  full primal **and dual** postsolve — forcing constraints, dominated
  columns, bound tightening with global dual recovery, parallel/duplicate
  rows, iterated to a fixpoint — is modeled on PaPILO's catalog and
  postsolve discipline.

## Starting-point conditioning: KRONOS

Two features that condition the starting point — the third rung of the
[second-opinion ladder](troubleshooting.md#the-second-opinion-ladder-what-those-extra-solves-in-your-log-are)
and the optional Adam warm-up (`start_point_conditioner=adam`, see
[Initialization](initialization.md#adam-warm-up-start_point_conditioneradam))
— come directly from reading **KRONOS**:

> Ahmed, M. G. T. and Hasan, M. M. F. (2026). "KRONOS: An algorithm for
> solving ill-conditioned nonlinear programs." *Computers & Chemical
> Engineering* **215**, 109839.
> [doi:10.1016/j.compchemeng.2026.109839](https://doi.org/10.1016/j.compchemeng.2026.109839)

KRONOS reformulates every inequality and bound as an equality with a
squared slack (`g ≤ 0` becomes `g + s² = 0`) and runs Newton on the full
KKT system with least-norm steps. POUNCE does not adopt that
reformulation — it is precisely the thing an interior-point filter line
search cannot digest, because at `s = 0` the derivative of `s²` vanishes
and the constraint Jacobian loses rank exactly on the active set, so LICQ
fails wherever the solution lives. What POUNCE took is what running the
two solvers against each other on KRONOS's own 244-problem benchmark set
made visible:

- **Stage 0 of KRONOS is Adam on a penalised merit**, run before the
  Newton phase. POUNCE reproduces it as
  `start_point_conditioner=adam`, generalised from KRONOS's
  equality-only `ρ‖h(x)‖²` to two-sided constraint bounds. It is
  off by default, for measured reasons documented with the option.
- **Where POUNCE lost, it usually lost at the starting point.** Fifteen
  models failed from their bundled start and thirteen of them solve
  cleanly from a start displaced by a relative `1e-2` — which is what the
  ladder's third rung now does automatically, and what
  `start_point_perturbation` exposes.
- **The failures had a shared shape worth naming out loud**, which is why
  a failing solve now reports whether the constraint Jacobian is
  rank-deficient at the starting point, and which variable or callback
  produced a non-finite value.

The head-to-head itself, and the measurements behind each default, are
written up in
[`dev-notes/degenerate-starts.md`](https://github.com/jkitchin/pounce/blob/main/dev-notes/degenerate-starts.md).
The short version: on identical starting points POUNCE solved 223 of
244 to KRONOS's 225, found the global optimum on 189 to KRONOS's 175,
and was about 12× faster end-to-end on the 208 both solved. Solving the
models *as KRONOS states them*, with the squared slacks, POUNCE manages
only 191 — which is the reformulation point above, measured.

With the third rung in place those become **239 solved and 199 global**,
for 34 extra solves and two seconds across the whole corpus. The
remaining three are `a10_perm`, `a29_rump` and `hong`.

## Contributors

- **David Bernal Neira** ([@bernalde](https://github.com/bernalde))
  designed and prototyped the auxiliary-equality preprocessing pass
  in [ripopt PR #32](https://github.com/jkitchin/ripopt/pull/32).
  POUNCE's `pounce-presolve::auxiliary` Phase-0 orchestrator (issue
  [#53](https://github.com/jkitchin/pounce/issues/53)) is a port of
  that work — Hopcroft-Karp matching, Dulmage-Mendelsohn partition,
  Tarjan SCC, block-triangular reduction, damped-Newton block
  solver, reduction frame with multiplier recovery — and ships
  with the `tutorial_flow_density{,_perturbed}.nl` and
  `gaslib11_steady.nl` test fixtures David vendored.
- **Milan Rother** ([@milanofthe](https://github.com/milanofthe))
  suggested the boundary value problem solver and the tritium
  gas-liquid-contactor (GLC) test problem behind
  [`docs/src/bvp.md`](bvp.md) and
  `python/examples/glc_feral_vs_scipy.py`. The GLC model is adapted from
  [pathsim-chem](https://github.com/pathsim/pathsim-chem)
  (`src/pathsim_chem/tritium/glc.py`, MIT License, Copyright (c) 2025
  PathSim).

## Key references

- Ahmed, M.G.T., Hasan, M.M.F. "KRONOS: An algorithm for solving
  ill-conditioned nonlinear programs." *Computers & Chemical
  Engineering* **215**, 109839 (2026).
  [doi:10.1016/j.compchemeng.2026.109839](https://doi.org/10.1016/j.compchemeng.2026.109839)
- Wächter, A., Biegler, L.T. "On the implementation of an
  interior-point filter line-search algorithm for large-scale
  nonlinear programming." *Mathematical Programming* 106(1), 25–57
  (2006). DOI
  [10.1007/s10107-004-0559-y](https://doi.org/10.1007/s10107-004-0559-y)
  — the algorithm POUNCE implements.
- Wächter, A., Biegler, L.T. "Line search filter methods for nonlinear
  programming: Motivation and global convergence." *SIAM Journal on
  Optimization* 16(1), 1–31 (2005). DOI
  [10.1137/S1052623403426556](https://doi.org/10.1137/S1052623403426556)
- Wächter, A., Biegler, L.T. "Line search filter methods for nonlinear
  programming: Local convergence." *SIAM Journal on Optimization*
  16(1), 32–48 (2005). DOI
  [10.1137/S1052623403426544](https://doi.org/10.1137/S1052623403426544)
- Fletcher, R., Leyffer, S. "Nonlinear programming without a penalty
  function." *Mathematical Programming* 91(2), 239–269 (2002). DOI
  [10.1007/s101070100244](https://doi.org/10.1007/s101070100244) — the
  filter concept underlying the line search.
- Pirnay, H., López-Negrete, R., Biegler, L.T. "Optimal sensitivity
  based on IPOPT." *Mathematical Programming Computation* 4(4),
  307–331 (2012). DOI
  [10.1007/s12532-012-0043-2](https://doi.org/10.1007/s12532-012-0043-2)
  — the sIPOPT method behind `pounce-sensitivity`.
- Duff, I.S. "MA57—a code for the solution of sparse symmetric
  definite and indefinite systems." *ACM Transactions on Mathematical
  Software* 30(2), 118–144 (2004). DOI
  [10.1145/992200.992202](https://doi.org/10.1145/992200.992202) — the
  optional `ma57` linear-solver backend.
- Goulart, P.J., Chen, Y. "Clarabel: An interior-point solver for
  conic programs with quadratic objectives." (2024).
  [arXiv:2405.12762](https://arxiv.org/abs/2405.12762) /
  [Clarabel.rs](https://github.com/oxfordcontrol/Clarabel.rs) — the
  conic interior-point design behind `pounce-convex`.
- Gleixner, A., Gottwald, L., Hoen, A. "PaPILO: A Parallel Presolving
  Library for Integer and Linear Optimization with Multiprecision
  Support." *INFORMS Journal on Computing* 35(6), 1329–1341 (2023). DOI
  [10.1287/ijoc.2022.0171](https://doi.org/10.1287/ijoc.2022.0171) —
  the presolve catalog and dual-postsolve model behind
  `pounce-convex::presolve`.
- Domahidi, A., Chu, E., Boyd, S. "ECOS: An SOCP solver for embedded
  systems." *European Control Conference* (2013), 3071–3076. DOI
  [10.23919/ECC.2013.6669541](https://doi.org/10.23919/ECC.2013.6669541)
  — the sparse second-order-cone KKT representation.
- Amos, B., Kolter, J.Z. "OptNet: Differentiable Optimization as a
  Layer in Neural Networks." *ICML* (2017), 136–145.
  [arXiv:1703.00443](https://arxiv.org/abs/1703.00443) — the implicit
  differentiation behind the `pounce.jax` convex layers.
- Wilkinson, M.D. et al. "The FAIR Guiding Principles for scientific
  data management and stewardship." *Scientific Data* 3, 160018
  (2016). DOI
  [10.1038/sdata.2016.18](https://doi.org/10.1038/sdata.2016.18) — the
  provenance model behind the [JSON solve report](json-output.md).
- Shin, S., Anitescu, M., Pacaud, F. "Accelerating optimal power flow
  with GPUs: SIMD abstraction of nonlinear programs and condensed-space
  interior-point methods." *Electric Power Systems Research* 236, 110651
  (2024). DOI
  [10.1016/j.epsr.2024.110651](https://doi.org/10.1016/j.epsr.2024.110651)
  and Pacaud, F., Shin, S., Montoison, A., Schanen, M., Anitescu, M.
  "Condensed interior-point methods for scalable nonlinear programming on
  GPUs." *Mathematical Programming Computation* (2026).
  [arXiv:2405.14236](https://arxiv.org/abs/2405.14236) — the condensed
  KKT system behind `kkt_system=condensed`, whose dual shift follows
  [MadNLP.jl](https://github.com/MadNLP/MadNLP.jl)'s implementation.
- Golub, G.H., Greif, C. "On Solving Block-Structured Indefinite Linear
  Systems." *SIAM Journal on Scientific Computing* 24(6), 2076–2092
  (2003). DOI
  [10.1137/S1064827500375096](https://doi.org/10.1137/S1064827500375096)
  — folding equality rows into the leading block of a saddle-point
  system.
- Regev, S., Chiang, N.-Y., Darve, E., Petra, C.G., Saunders, M.A.,
  Świrydowicz, K., Peleš, S. "HyKKT: a hybrid direct-iterative method
  for solving KKT linear systems." *Optimization Methods and Software*
  38(2), 332–355 (2023). DOI
  [10.1080/10556788.2022.2124990](https://doi.org/10.1080/10556788.2022.2124990)
  — the alternative that keeps the equality rows exact with conjugate
  gradients.
