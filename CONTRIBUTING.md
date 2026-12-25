# Contributing to POUNCE

Thanks for working on POUNCE. This file captures the few conventions that keep
a multi-solver, multi-registry project from drifting. The release mechanics
live in `dev-notes/cargo-release.md` and `dev-notes/pypi-release.md`; this file
is about getting a change *merge-ready*.

Opening a PR fills in `.github/pull_request_template.md`, which scaffolds the
narrative these PRs are expected to carry — problem with numbers, cause, fix,
blast radius, tests — and checklists the definition of done below.

## Enable the git hooks (one-time)

```sh
git config core.hooksPath .githooks
```

The `pre-commit` hook runs `cargo fmt --all -- --check`, mirroring CI so
formatting drift never reaches `main`.

## Setting up a source checkout (`make dev`)

```sh
make dev        # builds the CLI, stages it into python/pounce/bin/, and
                # builds the extension module (maturin develop --release)
```

Use this instead of a bare `cd python && maturin develop --release`. `maturin
develop` builds the extension module and **nothing else**, and the wheel's
`pounce` console script is a shim whose whole job is to exec a bundled binary
at `python/pounce/bin/pounce` — which `maturin develop` never creates. Before
gh #816 that made a dev install's CLI fail on every invocation, `--version`
included, and Pyomo reported the solver *unavailable* while an in-process
solve worked fine.

The shim now falls back to `target/release/pounce` or `target/debug/pounce`
when it can see that it is being imported out of a checkout, so a plain
`maturin develop` install is no longer broken — but it prints a notice on
every run saying it is standing in for the wheel's binary, and it is picking
up whatever cargo last built, which may not be what you think. `make dev`
stages the binary the way the wheel does and the notice goes away.

`python/pounce/bin/` is gitignored. `pyomo_pounce.check_binary()` reports
which binary a Pyomo solve would actually run, and `pounce --version` is the
one-second check that the CLI works at all.

## Definition of done for a user-facing change

POUNCE is a family of solvers (NLP filter-IPM, active-set SQP, convex/conic
IPM, SOS/Lasserre), and the recurring failure mode is *"the feature exists but
isn't documented where a user looks."* To avoid it, a change that adds or
changes user-visible behavior is not done until **all three** of these land in
the same PR:

1. **Code + test.** The behavior, with a test that pins it (Rust `cargo test`
   and/or Python `pytest`).

   A handful of Python tests are marked `slow` — currently one, the
   phase-envelope reproduction, which costs ~9 minutes of CI on its own.
   `pytest python/tests` still runs them; the `Python tests (jax)` job
   deselects them on a PR that touches neither `python/pounce/examples/`
   nor `python/pounce/jax/`, and runs them in full on every push to `main`.
   The job logs which choice it made and why. Mark a new test `slow` only
   if it costs minutes *and* nothing outside those paths can move it.

2. **CHANGELOG entry.** Add a bullet under the `## [Unreleased]` section of
   `CHANGELOG.md` (create that section if it is absent — it sits directly above
   the most recent released version). One entry per feature, in the user's
   terms, naming the surface(s) it affects (CLI / Python / Pyomo). At release
   time the section is renamed to the version and dated.

3. **Book section.** Update the rendered book under `docs/src/`. A brand-new
   page **must** be linked from `docs/src/SUMMARY.md` — an unlinked page is
   invisible in the book, and `scripts/check-docs-consistency.sh` (run in CI)
   will fail the build until it is wired in.

   In particular, anything that changes **which solver handles which problem
   class** — a new solver, a new routing rule, a new `solver_selection` value,
   a class moving from local to global — must update the cross-solver landscape
   docs as a unit (see ownership below), not just the page for the one solver.

## Cross-solver documentation ownership

The cross-solver "landscape" docs are easy to update piecemeal and leave
inconsistent. These three pages must always agree and are owned, as a unit, by
the maintainer (**@jkitchin**) — flag a reviewer on any PR that touches solver
routing or problem-class coverage:

- `docs/src/choosing-a-solver.md` — the solver-landscape map and the
  "at a glance" table.
- `docs/src/lp-qp-routing.md` — how `auto` classifies a problem and the
  `solver_selection` values.
- `docs/src/python.md` — the Python entry points and auto-routing behavior.

When a solver lands or changes its problem-class coverage, update all three in
the same change so a reader gets one coherent story regardless of which page
they land on.

## CI guards worth knowing about

These run on every PR; run them locally before pushing to get fast feedback:

- `scripts/check-release-consistency.sh` — the three registry versions agree
  and the crates.io publish list matches the workspace in topological order.
- `scripts/check-docs-consistency.sh` — every `docs/src` page is reachable
  from `SUMMARY.md` and every TOC link resolves.
- `cargo fmt --all -- --check`, `cargo clippy`, `cargo test`, and the Python
  test suite (see `.github/workflows/ci.yml`).
- The `msrv` job: `cargo check --workspace --all-targets --locked` on the
  declared Minimum Supported Rust Version (next section).

## Minimum Supported Rust Version

The workspace declares `rust-version = "1.89"` once, in `[workspace.package]`
of the root `Cargo.toml`; every crate inherits it with
`rust-version.workspace = true`, so it is published with each crate on
crates.io. 1.89 was chosen ahead of FERAL, whose AVX-512 kernels need it: 1.89
stabilized the AVX-512 target features, and FERAL raises its own floor to use
them. Bumping here first lets POUNCE take that release with no further change.
The floor POUNCE's own code needs is 1.88, the first release with `if let … &&
…` chains, which `pounce-nlp` uses; `home` (via `rustyline` in `pounce-cli`)
also requires 1.88. Edition 2024 alone would allow 1.85.

The `msrv` CI job builds every target on exactly that toolchain, because every
other job uses `stable` and would never notice the floor moving. Locally:

```sh
rustup toolchain install 1.89
cargo +1.89 check --workspace --all-targets --locked
```

Raising the MSRV is allowed, but do it on purpose, in one change: bump
`rust-version` in `Cargo.toml` and the toolchain in the `msrv` job together
(the job fails if they disagree), update the version in README.md's "From
source" section, and record it in CHANGELOG.md. Do not raise it just to
silence the job on a `cargo update`: with `resolver = "3"`, Cargo already
prefers dependency versions compatible with the declared `rust-version`, so a
dependency that needs a newer rustc is a choice someone made, not drift.

## Measuring coverage (`make coverage`)

Use `make coverage` (or `make coverage-quick` to skip the slow pytest suite),
**not** `cargo llvm-cov --workspace`.

`.github/workflows/coverage.yml` runs the same script on every push to `main`
and uploads the result to [Codecov](https://codecov.io/gh/jkitchin/pounce) —
so the badge, the Codecov trend, and what you get locally are all produced by
one code path. That job is a *measurement*, not a test gate: it deliberately
does not fail on a failing test (`ci.yml` does that). It does fail if the
report is untrustworthy — see the `pounce-py` sanity check below, which it
asserts.

**It does not run on pull requests.** The job takes 33–40 minutes against
ci.yml's ~10, so running it on PRs left every PR visibly un-green for half an
hour after the checks that can actually reject it had passed. Nothing blocked
on the number, so the wait bought nothing. If a particular branch does need a
number before it merges, run it on demand: Actions → Coverage → Run workflow →
pick the branch. Do that too for any PR that edits `coverage.yml` itself —
without a `pull_request` trigger, nothing else proves the workflow still runs
before you merge it.

`cargo llvm-cov` instruments and runs only the Rust test suite. Large parts of
POUNCE are exercised solely through the Python extension (`pounce._pounce`) or
through the CLI driven by pytest/pyomo, and those paths read as 0% in a
Rust-only report. That makes the report actively misleading as a "what is
under-tested?" signal: it invents gaps that are in fact well covered. Nor can
`cargo llvm-cov report` fix this after the fact — it has no `--object` flag, so
it can never attribute the extension module's profile data.

`scripts/coverage-combined.sh` therefore drives `llvm-profdata` / `llvm-cov`
directly and passes every instrumented artifact — the Rust test binaries, the
CLI, and the installed `.so` — as an explicit `-object`. It needs
`rustup component add llvm-tools-preview`. Outputs land under
`target/coverage-combined/`:

- `summary.txt` — per-file table across all sources.
- `core.txt` — the numerical core only (`pounce-algorithm`, `pounce-qp`,
  `pounce-linsol`, …), ranked by uncovered regions. Diagnostics, dump, and
  binary paths are excluded deliberately: low coverage there is real but cannot
  corrupt a solve, and it would otherwise crowd out the gaps that can.
- `lcov.info` — for editor/CI consumption.

As a sanity check that the attribution actually worked: `crates/pounce-py/*`
is reachable *only* through the extension module, so those rows read 0% in a
Rust-only report and 60–90% here. If you see `pounce-py` at zero, the `.so`
did not get attributed and the whole report is suspect.

Three things to know before running it:

- **The run leaves `python/pounce/_pounce*.so` built with instrumentation**,
  which is slower and can upset timing-sensitive tests. Restore it with
  `make python-ext` (or `cd python && maturin develop --release`). It also
  stages an instrumented debug CLI at `python/pounce/bin/pounce`, so that the
  pyomo-pounce suite has a bundled binary it will trust (its `conftest.py`
  refuses an unvetted `pounce` on `PATH`) and the CLI paths get measured
  instead of reading 0%. Both are gitignored; `rm -f python/pounce/bin/pounce`
  when you want the plain source checkout back.
- **`test_qp_solve_releases_the_gil` fails during the run.** That is expected,
  not a regression: it asserts that a QP solve actually releases the GIL by
  timing concurrent threads, and the instrumentation overhead breaks the
  timing margin. It passes normally once the extension is restored. Any *other*
  failure is worth investigating.
- **Build everything under instrumentation first, then run, then report.**
  Rebuilding any artifact between profiling and reporting changes its
  coverage-mapping hash and silently yields a 0% report. The script already
  orders itself this way; keep that invariant if you edit it.
