# Summary

[Introduction](introduction.md)

# Getting Started

- [Installation](installation.md)
- [Docker & Containers](docker.md)
- [Quick Start](quick-start.md)
- [Choosing a Solver](choosing-a-solver.md)
- [How POUNCE Solves a Model](flowsheet.md)

# Command-Line Interface

- [Running Solves](cli.md)
- [Solver Options](options.md)
- [LP / QP Solver Routing](lp-qp-routing.md)
- [Convex Solver: LP, QP, SOCP](convex-solver.md)
- [Global Optimization](global-optimization.md)
- [Solution Output](solution-output.md)
- [JSON Solve Report](json-output.md)
  - [Schema v1 Reference](schema/solve-report-v1.md)
- [Diagnosing a Model](diagnose.md)
- [Verifying Solutions](verify.md)
- [Sensitivity Analysis](sensitivity.md)
- [Sessions: Factor-Once / Solve-Many](sessions.md)
- [Continuation over a Parametric NLP Sequence](continuation.md)
- [Differentiable Solves & the DiffHandoff Contract](differentiable-solves.md)
- [Interactive Debugger](debugger.md)

# Integrations

- [Pyomo](pyomo.md)
- [GAMS](gams.md)
- [CasADi](casadi.md)
- [Python API](python.md)
- [Julia and JuMP](julia.md)
- [C API](c-api.md)
- [Rust API](rust.md)
  - [Path Following & Inverse Mapping](path-following.md)
- [Curve Fitting](curve-fitting.md)
- [Boundary Value Problems](bvp.md)
- [Phase Envelopes & Inverse Mixture Design](phase-envelope.md)
- [Advanced-Step NMPC for a CSTR](asnmpc-cstr.md)
- [Catalyst-Pellet Inverse Design](catalyst-pellet.md)
- [Complementarity Constraints (MPCC)](complementarity.md)
- [Phase-Changing Flash as an MPCC](flash-mpcc.md)
- [A Vented Flash Drum as a Dynamic MPCC](dynamic-flash.md)
- [Cold Startup of a Tray Unit as a Dynamic MPCC](startup-column.md)
- [ODE / DAE Initial Value Problems](ode.md)
- [Implicit DAEs](dae.md)
- [Glass Box / Black Box Optimization](trf.md)
- [WebAssembly: POUNCE in the Browser](wasm.md)

# Global Search

- [Finding Multiple Minima](find-minima.md)
  - [Choosing a Method](find-minima-choosing.md)
  - [From the CLI](find-minima-cli.md)
- [Resumable Solves and Batched Multistart](resumable.md)

# Reference

- [Algorithm & Workspace](algorithm.md)
- [Initialization and Warm Starts](initialization.md)
- [Active-Set SQP & Warm Starts](active-set-sqp.md)
  - [Design Note](active-set-sqp-warm-start.md)
- [Crossover](crossover.md)
- [Scaling](scaling.md)
- [Feasibility-Based Bound Tightening](fbbt.md)
- [Auxiliary-Equality Preprocessing](auxiliary-presolve.md)
- [Troubleshooting Recipes](troubleshooting.md)
- [Benchmarks](benchmarks.md)
  - [The Warm-Start Benchmark](warm-start-benchmark.md)

# Appendix

- [Ask POUNCE: the Docs Assistant](ask.md)
- [Color Theme](color-theme.md)

---

[Acknowledgments](acknowledgments.md)
