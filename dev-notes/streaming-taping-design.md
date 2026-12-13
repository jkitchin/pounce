# Taping rows a chunk at a time (gh#1261, remaining item)

Status: design, with the core claim prototyped and tested. Nothing user-facing
has changed yet.

## What is left of gh#1261

`NlProblemBuilder` ([jkitchin/pounce#1263]) copies each chunk of a frontend's
`NlExpr` rows into the problem's own trees as it arrives. The caller can then
drop its chunk. The problem's trees still live until `build`, which tapes every
row and only then frees them (`keep_expressions=False`). On the #1261
reproducer shapes that leaves:

| | peak RSS | in use after build | stranded after build |
|---|---:|---:|---:|
| nonlinear rows, builder | 1279 B/row | 769 | 516 |
| shared kinetics rows, builder | 2060 | 1284 | 785 |

(Measured for #1263: `mallinfo2` and `ru_maxrss`, N = 2048 and 8192, one
process per run.) The stranded column is mostly the problem's trees: millions
of ~40 B allocations, freed together at the end, which glibc keeps. If each
chunk is taped as soon as it arrives and its trees are freed straight away,
the next chunk reuses that memory. Then the stranded heap is bounded by one
chunk instead of the whole model, and the peak drops by about the same amount.

## Why the build needs every tree today

`NlTnlp::build` (`crates/pounce-nl/src/nl_reader.rs`) does, in order:

1. Collect funcall ids and resolve externals. *Not an issue here:*
   `NlProblem::from_expressions` refuses imported functions, so a
   frontend-built problem never has any.
2. Recognize quadratic rows. *Per row.* `QuadraticStructure::new(m)` sizes
   `form_of_row` up front, so it needs a grow-by-rows constructor. That is a
   small change in `pounce-nlp`.
3. Split each taped row into summands. *Per row.*
4. **Hybrid shared-CSE tape.** A CSE body is promoted into the shared prelude
   when **two or more summands across the whole model** reach it
   (`count_cse_appearances`). Two gates on op ratios over **every row**
   (`HYBRID_JAC_MIN_OP_RATIO`, `HYBRID_HESS_MIN_OP_RATIO`) then decide whether
   to keep the hybrid tape, the flat tapes, or both. *This is the only step
   that needs all the trees at once.*
5. Build flat tapes, Hessian pairs, and Jacobian columns row by row. *Needs
   only the flat tape ops.*
6. Hessian pattern, quadratic slot binding, coloring, peel veto. *Needs only
   tapes.*

So the design problem is step 4: making the promotion and the gates
decidable after the trees are gone, with every tape still identical op for op.

## The lowered form

Each chunk's rows are lowered into a tree-free form that holds what both the
flat tapes and the hybrid tape are built from. The trees then go.

- **Summand form.** Each summand is a list of `SummandOp`s: the ops
  `build_into_summand` would emit, with a promoted CSE standing as
  `Shared(body id)` at the point the builder reaches it.
- **Body form.** Each promoted body is stored in the same form, with **every**
  nested `Cse` as `Shared(body id)`. Both `build_recursive` memos key every
  `Cse` they meet: the flat tape's memo is per tape, the prelude's is global.

From these:

- **A flat tape** is the summand form replayed. Each `Shared` body not yet
  emitted in this tape is expanded at the point where it stands. That is
  exactly `Tape::build_scaled_into`'s emission order.
- **The hybrid tape** replays the summand forms in order. Each `Shared` becomes
  a prelude slot, and a body is expanded into the prelude the first time it is
  reached. That is exactly `HybridTape::build_multi_scaled` passes 1 and 2.
  Pass 3 (reach and variables) reads only ops, so it runs unchanged.

### Why not splice the prelude into each summand

A flat tape cannot be rebuilt from a finished hybrid tape by splicing each
summand's prelude reach in, either in DFS order or in prelude index order.
Both reorder ops relative to `build_recursive`, which moves the reverse-sweep
summation order:

- `x^-n` is lowered as base, multiply chain, `Const(1)`, `Div`. A DFS from the
  `Div` emits `Const(1)` first.
- A body already in the prelude was emitted ahead of the body that reaches it,
  but the flat tape emits it at the point it is reached.

The body form records where each nested body is reached, which is the
information a splice loses.

### Prototype and evidence

`LoweredSummands` in `crates/pounce-nl/src/nl_tape.rs` implements the form
(crate-private, with raw-pointer keys for now; see below). The tests in
`nl_reader.rs` (`lowered_summands_tests`) assert, op for op through `Debug`,
that the form rebuilds:

- every summand's flat tape (`Tape::build_scaled`);
- the hybrid prelude and every hybrid summand's ops and root slot
  (`HybridTape::build_multi_scaled`);
- the flat op count `HybridTape::op_counts` predicts, so the gates are fed
  the same numbers.

They run under both summand splits (`.nl` and frontend DAG with hand-offs), on:

| test | cases | promotes a body |
|---|---:|---:|
| synthetic: `x^-n` on shared bodies, a body reached after it entered the prelude, a body reached twice in one summand | 2 | 2 |
| every `.nl` fixture in `crates/pounce-cli/tests/fixtures` | 152 × 2 | **0** |
| seeded random DAGs: nested shared bodies, every constant-power case, exponents behind a `Cse`, scaled sums | 300 × 2 | ≥ 300 (asserted) |

**The fixture corpus does not reach promotion at all.** No fixture's rows
share a CSE across summands, so the fixture test only shows that the
no-sharing branch is exact. Mutation check: lowering `x^-n` in splice order
fails all three tests. Inlining nested bodies (the second rule above) fails the
synthetic and random tests, and the fixture test stays green. The random test
is the guard for the promoting branch, and the frontend-DAG shapes of #1232
and #1261 should be added as fixtures when the builder lands.

## Promotion across chunks

One-shot promotion counts summands over every row. A chunk only sees its own.
Two rules make the count exact without holding trees:

1. **What becomes a body.** A `Cse` is lowered as a body if it is referenced
   at least twice within its chunk (all references, not just per summand), or
   if an earlier chunk already made it a body. Otherwise it is inlined, as
   `build_into_summand` inlines a non-promoted body.
2. **Promotion at finalize.** A body's summand count (`count_cse_appearances`'
   semantics: once per summand that reaches it, transitively through bodies)
   is summed over chunks. Whether it is promoted is decided in `finish`. A body
   that ends up not promoted is inlined into each summand's local ops when the
   hybrid summands are built, with a per-summand memo. That is what
   `build_into_summand` does with a non-promoted `Cse`.

With these rules the hybrid tape matches the one-shot build whenever every
`Cse` that recurs across chunks was referenced at least twice in the first
chunk that held it. `pounce-py`'s `Materializer` only ever produces that case.
It shares a body across chunks only after some chunk has reached it twice, and
otherwise inlines distinct copies. A Rust caller handing over its own `Arc`s
could break the condition. Flat tapes stay exact even then; only the hybrid
prelude could come out smaller than one call's. Open question 1 covers this.

**Keys.** Body ids are keyed by the problem tree's `Cse` address. The
prototype's raw pointers are sound only while the trees live. The builder
keys bodies the way `Materializer` does: by address, holding a `Weak`, so a
freed address cannot be reused and mistaken for a known body. It prunes on
the same doubling schedule.

## Memory during the build

- **Summands that reach no body.** These are almost all of discopt's
  nonlinear rows. Their flat tape is built directly into the `TapeSet` arena
  when the chunk is lowered, so they cost no form. If the hybrid tape ends up
  serving every evaluator, they are wrapped as `Local` ops at finalize.
- **Summands that reach a body** (kinetics rows) keep their form until
  finalize. The forms are stored in one arena per chunk. At finalize, each
  chunk is expanded into flat tapes and/or hybrid summands and its arena is
  dropped, so the transient is about one chunk plus the body forms.
- Everything held across chunks lives in a few large `Vec`s, not small boxes,
  so freeing it returns memory instead of stranding it.
- `TapedBody` summaries (support, affine proof, quadratic read-out) are
  computed per row from the tree at lowering, exactly as
  `drop_expression_trees` does now.

**Expected, not measured.** The stranded heap should fall from about
0.5–0.8 KiB/row to about one chunk's trees. Peak RSS should fall by about the
same amount. Peak becomes in-use-after-build plus one chunk plus the finalize
transient (coloring and pattern), which exists today too.

## API

- **Rust** (`pounce-nl`): `NlTnlpBuilder::new(n, x_l, x_u, x0, var_names)`,
  `add_rows(rows, g_l, g_u, con_linear, con_names)` (validates the whole
  chunk first, like `NlProblemBuilder`), and
  `finish(objective, minimize, obj_constant) -> Result<NlTnlp, String>`. The
  objective is taped from its tree at `finish`, as today. It is not part of
  the hybrid tape. The result is an `NlTnlp` whose bodies are all
  `NlBody::Taped`, the same as `keep_expressions=False`: `con_expr` panics,
  and a rebuild or FBBT is refused by name.
- **Python**: `NlProblemBuilder(n, ..., keep_expressions=False)`, as a
  constructor argument, because it has to be known before the first chunk.
  `build(..., keep_expressions=True)` on such a builder raises. The default
  stays `True` (today's behaviour), so discopt opts in by passing it.

## Plan

**P1. Productionize `LoweredSummands`.**
- `Weak` keys and pruning.
- The chunk rules above, with promotion moved to finalize.
- Per-chunk arenas, and flat tapes built directly for summands that reach no
  body.
- Tests:
  - the existing op-for-op tests;
  - chunk-split invariance: the same rows in 1, k, or m chunks give identical
    flat tapes, prelude, and hybrid summands whenever the cross-chunk
    condition holds;
  - one fixture where the condition fails, asserting that flat tapes stay
    exact.

**P2. `NlTnlpBuilder` in `pounce-nl`.**
- Factor `NlTnlp::build`'s tree-free tail (steps 5–6 plus assembly) into
  `assemble`, called by both paths.
- Make `QuadraticStructure` growable by rows.
- Differential test: the builder against `NlTnlp::try_new` followed by
  `drop_expression_trees`, compared op for op and entry for entry on every
  table (flat and hybrid tapes, gates, `jac_cols`, Hessian pattern and mask,
  `var_color`, decoding, peel set, quadratic forms). Run it on the fixtures,
  the random DAGs, and #1232- and #1261-shaped models.
- Run the fixture sweep against a baseline binary. The sweep drives the `.nl`
  path, so it diffs empty unless the `assemble` refactor moves something, and
  that refactor is exactly what it checks.

**P3. Python.**
- The constructor argument.
- Bit-for-bit tests against `build_nl_problem(keep_expressions=False)`:
  values, Jacobian, Hessian, sparsity, an identical solve.
- Measure with the #1263 probe (`mallinfo2`, `ru_maxrss`, N = 2048 and 8192,
  both row shapes), and report against the table above.
- CHANGELOG, `docs/src/python.md`.

**P4. discopt.** Pass the flag in its chunked build (discopt#2324).

Not a trajectory change. No evaluated number may move, and the differential
tests are the bar.

## Open questions

1. **Cross-chunk single references from a Rust caller.** Options:
   - (a) document that flat tapes are exact and the hybrid prelude may be
     smaller;
   - (b) track each inlined `Cse` by `Weak` too, so a recurrence is detected
     and reported;
   - (c) lower every `Cse` as a body.

   (b) and (c) cost a map entry per private `Cse`. Pick after measuring how
   many there are on discopt's rows.
2. **Should the one-shot `.nl` path use the lowered form too?** One code path
   would make the equivalence hold by construction. But the one-shot path
   decides the gates *before* building either tape (gh#1235), and on #1232's
   reproducer the forms would add a transient about the size of the hybrid
   tape. Keep it separate until that is measured.
3. **`max_tape_n` and scratch sizing.** These are read off the flat tape
   lengths. Summands kept as forms only know their expanded length at
   finalize. That is fine because sizing happens at finalize, but it must not
   be read earlier.

[jkitchin/pounce#1263]: https://github.com/jkitchin/pounce/pull/1263
