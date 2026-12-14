# Taping rows a chunk at a time (gh#1261, remaining item)

Status: P4 done on a discopt branch, not yet merged there.
`pounce.NlProblemBuilder(n, ..., keep_expressions=False)` tapes each chunk as
it is added, through `NlTnlpBuilder` (`crates/pounce-nl/src/nl_stream.rs`, P2)
and the lowered form (`crates/pounce-nl/src/nl_lowered.rs`, P1). discopt's
chunked build passes the flag when the installed pounce takes it, so it
reaches discopt users with the first pounce release that has it.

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
  `build_recursive` would emit, with **every** `Cse` standing as
  `Shared(body id)` at the point the builder reaches it.
- **Body form.** Each body is stored once in the same form, its nested `Cse`s
  again as `Shared(body id)`. Both `build_recursive` memos key every `Cse`
  they meet: the flat tape's memo is per tape, the prelude's is global.

From these:

- **A flat tape** is the summand form replayed. Each `Shared` body not yet
  emitted in this tape is expanded at the point where it stands. That is
  exactly `Tape::build_scaled_into`'s emission order.
- **The hybrid tape** replays the summand forms in order. A promoted body is
  expanded into the prelude the first time any summand reaches it, and stands
  as `Shared(prelude slot)`. A body that is not promoted is inlined, memoized
  per summand, which is what `build_into_summand` does with a `Cse` below the
  bar. That is exactly `HybridTape::build_multi_scaled` passes 1 and 2. Pass 3
  (reach and variables) reads only ops, and is now `HybridTape::from_parts`,
  which both paths call.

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

### Evidence

The tests in `nl_lowered.rs` assert, op for op through `Debug`, that the form
rebuilds:

- every summand's flat tape (`Tape::build_scaled`);
- the hybrid prelude and every hybrid summand, reach and variable lists
  included (`HybridTape::build_multi_scaled`);
- the op counts `HybridTape::op_counts` reports, so the gates are fed the
  same numbers.

Each case runs under both summand splits (`.nl` and frontend DAG with
hand-offs), and with the summands in one chunk, one per chunk, and in chunks
of three. All of them must agree.

| test | cases | branch it reaches |
|---|---:|---|
| synthetic: `x^-n` on shared bodies, a body reached after it entered the prelude, a body reached twice in one summand | 2 | promotion |
| touched: a body that is a `Cse` exponent in one summand, or the base of `x^0`, and emitted in another | 1 | promotion through touched bodies |
| every `.nl` fixture in `crates/pounce-cli/tests/fixtures` | 152 × 2 | **no sharing only** (none promotes, none is flat-only) |
| conditionals, comparisons, logic and min/max lists inside shared bodies, in a second chunk | 2 | flat-only |
| seeded random DAGs: nested shared bodies, constant bodies used as exponents, every constant-power case, scaled sums | 300 × 2 | promotion (≥ 300 asserted) |
| the same rows built a chunk at a time and **freed after each chunk**, keeping alive only bodies a later chunk reaches | 120 | promotion across chunks, address reuse |
| prune: 200 chunks of dead keys plus one live one | 1 | pruning |
| kinetics rows, measured (below) | 2 | both splits |

Mutation checks. Each one below fails at least one test:

| mutation | caught by |
|---|---|
| no touch for a `Cse` exponent | touched, random |
| no touch for the base of `x^0` | touched, random, freed chunks |
| promote at a count of 1 | synthetic, random, freed chunks |
| `x^-n` in splice order | every test but touched and prune |
| no per-summand memo for inlined bodies | random, freed chunks |
| prune live keys too | prune only |

The fixture test catches none of the promotion mutations, because no fixture
reaches promotion.

## Promotion across chunks

One-shot promotion counts summands over every row. P1 makes the count exact
for any chunking:

1. **Every `Cse` is a body**, not only the ones a chunk sees twice (open
   question 1, option (c)). A body reached once in each of two chunks has one
   id and is counted twice. Before P1 the design inlined single-reference
   bodies and relied on the `Materializer` never sending one across chunks.
   That is no longer needed.
2. **Promotion is decided at finalize** (`LoweredSummands::promoted`): a body
   is promoted when two or more summands reach it, transitively through
   bodies, as `count_cse_appearances` counts.
3. **Touched bodies count.** `count_cse_appearances` also counts `Cse`s in
   positions no builder emits: an exponent behind a `Cse`, which `peek_const`
   reads through, and the base of `x^0`. Lowering records these as *touched*
   (per summand, and among a body's kids) so the count is the same number.
   Without this, a body reached that way in one summand and emitted in another
   would be promoted by one call and not here. The prototype got this right
   only because it counted over the trees.

**Keys.** A body is keyed by its `Cse`'s address, holding a `Weak`. The `Weak`
keeps the allocation, so the address cannot be reused while the entry exists.
It does not keep the tree. `add_chunk` drops entries whose tree is gone, once
the map has doubled since the last scan (the `Materializer`'s schedule). A
dropped entry's body keeps its id and form, which is all the tapes need.

## Memory during the build

**Measured (P1), kinetics rows** (`what_the_form_holds_on_kinetics_rows`: 64
steps × 28 rows, five rate bodies per step):

| split | flat tapes | form |
|---|---:|---:|
| `.nl` | 336 B/row | 158 B/row (144 summands + 14 bodies) |
| frontend DAG (what `pounce-py` builds) | 336 B/row | **336 B/row** |

Under the frontend split each rate is a summand's hand-off, and
`split_top_sums_handoffs` looks through it. So no summand reaches a `Cse`, the
form is the flat tapes op for op, and nothing is shared. (One call over every
row shares nothing on these rows either.) Discopt's nonlinear rows have no
sharing at all. So on the rows this work targets, **the form is a full second
copy of the flat tapes** until finalize expands it.

That makes the next point a requirement for P2, not an option:

- **A summand that reaches no body is written straight into the final
  `TapeSet` arena when its chunk is lowered.** A summand that reaches a body
  gets a reserved range of exactly its expanded length (computable at
  lowering, as `op_counts` does) and keeps its form. Finalize fills the
  reserved ranges in place. With no body anywhere, the form then holds
  nothing and the flat tapes are never copied. If the hybrid ends up serving
  every evaluator, it reads the body-free summands back out of the arena as
  `Local` ops.

Also:

- Everything held across chunks lives in a few large `Vec`s, not small boxes,
  so freeing it returns memory instead of stranding it.
- `TapedBody` summaries (support, affine proof, quadratic read-out) are
  computed per row from the tree at lowering, exactly as
  `drop_expression_trees` does now.
- The key map is transient: its entries die with their chunk's trees and are
  pruned.

**As built (P2).** A body-free summand's flat tape goes into one `direct`
arena when its chunk is lowered, and nothing else of it is kept. A summand
that reaches a body keeps its form. At finalize `into_flat_tapes` grows
`direct` to the total flat length, moves the direct tapes backward into their
final places, and expands each form into the gap left for it: one arena, no
second copy. The one transient is the `Vec` growth itself, when the
allocator cannot extend in place. On the target rows, which reach no body,
the arena already holds every op and the growth is zero.

**Measured (P3)** with `python/benchmarks/builder_memory_probe.py`: N steps
× 28 states, linear parts via `con_linear`, one step per chunk, one process
per run, N = 8192 (N = 2048 within 1%, except shared rows' stranded heap,
156). B/row:

| | peak RSS | held after | in use after | stranded after |
|---|---:|---:|---:|---:|
| nonlinear, `build_nl_problem` | 2667 | 2422 | 709 | 1713 |
| nonlinear, builder keeping trees | 1421 | 1356 | 709 | 647 |
| nonlinear, **taping builder** | **902** | **801** | 711 | **90** |
| shared, `build_nl_problem` | 2383 | 2190 | 910 | 1280 |
| shared, builder keeping trees | 1461 | 1438 | 911 | 527 |
| shared, **taping builder** | **1169** | **1094** | 913 | **182** |

This probe's rows are not discopt's arena lowering, so its absolute figures
differ from the #1263 table at the top (shared rows: 911 against 1284 B/row
in use). The comparisons within it are like for like.

The first measurement had the taping builder at 780 B/row in use on
nonlinear rows, 71 more than the tree builder, though every table compared
equal through `Debug`. It was capacity: `direct` and the per-row vectors
(`con_nonlinear`, `con_linear`, bounds, names) grew by doubling, while the
one-call build allocates them exactly. `finish` and `into_flat_tapes` now
shrink them. A `Debug` comparison cannot see capacity, so only the probe
guards this.

**macOS (gh#1356).** The P3 measurement was glibc only. On macOS the same
probe had the taping builder's physical footprint 300–430 B/row *above* the
tree builder's on `shared` rows, though it held less heap: macOS keeps freed
large blocks resident for reuse, and `sum_ops`, the summand form store, was
the one large transient only this builder has. Grown by doubling, it freed
blocks adding up to its whole size while chunks arrived, then freed its 80
MiB block whole after `into_flat_tapes`; nothing later asked for blocks that
size. It now grows 4× at a time (`LoweredSummands::push_form`) and is shrunk
in place a MiB at a time as `into_flat_tapes` replays it
(`release_forms_from`), which returns its pages at once. The replay scratch
(`Replay`, two `u32` per body in the model) is also kept across chunks on the
builder, instead of being allocated, zeroed and freed per `add_rows`. What
was traced, what was tried and the remaining gap are in
`dev-notes/known-limitations.md`; the probe now runs on macOS (`STEPS=` sets
steps per chunk).

## API

- **Rust** (`pounce-nl`): `NlTnlpBuilder::new(x_l, x_u, x0, var_names)`,
  `add_rows(rows, g_l, g_u, con_linear, con_names)` (validates the whole
  chunk first, like `NlProblemBuilder`), and
  `finish(objective, minimize, obj_constant) -> Result<NlTnlp, String>`
  (`check_objective` first, to retry a bad objective without losing the
  builder). The
  objective is taped from its tree at `finish`, as today. It is not part of
  the hybrid tape. The result is an `NlTnlp` whose bodies are all
  `NlBody::Taped`, the same as `keep_expressions=False`: `con_expr` panics,
  and a rebuild or FBBT is refused by name.
- **Python**: `NlProblemBuilder(n, ..., keep_expressions=False)`, as a
  constructor argument, because it has to be known before the first chunk.
  `build(..., keep_expressions=True)` on such a builder raises. The default
  stays `True` (today's behaviour), so discopt opts in by passing it.

## Plan

**P1. Productionize `LoweredSummands`. Done.**
- `Weak` keys and pruning; every `Cse` a body; touched bodies; promotion at
  finalize; all opcodes lowered, with a flat-only flag once a chunk holds one
  the hybrid refuses; `HybridTape::from_parts`.
- Tests and mutation checks above.
- Not done, moved to P2: writing body-free summands straight into the
  `TapeSet` (see Memory). It needs the `TapeSet` the build owns.

**P2. `NlTnlpBuilder` in `pounce-nl`. Done.**
- Body-free summands into one arena, expanded in place at finalize (see
  Memory).
- `NlTnlp::build`'s tree-free tail is `NlTnlp::assemble(TapedParts)`, called
  by both paths. `TapeSet::from_parts` and `QuadraticStructure::add_rows`
  are new; `fold_frontend_linear_row` takes the quadratic store and the
  `frontend_dag` flag instead of the problem.
- `add_rows` checks the whole chunk before storing anything, so a refused
  chunk leaves the builder as it was.
- **The one difference from the one-call build is a quadratic form's id.**
  The one-call build pushes the objective's form first; the builder pushes it
  last, because the objective comes last. Forms are evaluated by role (the
  objective's, then each row's), never by id, so no table outside the store
  and no evaluated number moves. The test compares forms by role.
- Differential test (`nl_stream.rs`): the builder against `NlTnlp::build` +
  `drop_expression_trees`, on every field of the `NlTnlp` through `Debug`
  (tapes, hybrid tape and gates, `con_flat`, `jac_cols`, Hessian pattern and
  mask, coloring, decoding, peel set, the `Taped` bodies), the forms by role,
  and the bits of `eval_f`, gradient, `eval_g`, Jacobian and Hessian
  structure and values, and `hessian_vector_products`, at two points. Over
  four chunkings (one chunk, one row each, thirds, an empty chunk between
  halves), both quadratic settings and all three hybrid policies, each chunk
  deep-copied so the trees are really freed as they go:
  - 60 random shared-body models with quadratic rows, folded constant rows,
    linear parts and names. Reached: a folded row in 45, an objective form
    after row forms in 31, a promoted body in 57, a hybrid kept by a gate in 3.
  - a heavy shared body in every row (#1232's shape: both gates on, flat
    tapes never laid out) and a light one (`WhenUsed` drops it);
  - `m = 0`, and every row a form;
  - all 152 `.nl` fixtures without external functions, objective linear part
    folded into the tree.
  - Mutations caught (8 of 8): linear columns of folded rows, trees kept,
    `lin_folded` always handed on, `row_start` off by one, flat tapes always
    laid out, Hessian gate never on, quadratic rows off, `jac_nnz` off by one.
- Fixture sweep against `main` (5fb4ae23): **empty diff** over 318
  fixture-legs (159 exact, 159 L-BFGS). It drives the `.nl` path, so it
  checks the `assemble` extraction, not the builder.

**P3. Python. Done.**
- `NlProblemBuilder(..., keep_expressions=False)`: each chunk is
  materialized as before (`Materializer`), then handed to
  `NlTnlpBuilder::add_rows` and freed. `build`'s `keep_expressions` defaults
  to the builder's; `True` on a taping builder raises before consuming it.
- The whole chunk is checked before the materializer sees it, through
  `NlTnlpBuilder::check_rows` (which now also screens bounds, at add rather
  than at `build`). That keeps a refused chunk from leaving sharing state
  behind. Nothing observable from Python depends on it, so no test pins it.
- Rust (`pounce-py`): `taping_each_chunk_builds_what_dropping_the_trees_does`,
  the whole `NlTnlp` through `Debug` and every evaluator, on kinetics, deep
  and spine rows, at chunkings that keep the shared-prelude tape (deep by
  seven, spine by three) and that lose it (deep by row).
- Python (`test_nl_build.py`, 11 new): bit for bit against the tree builder
  and `build_nl_problem(keep_expressions=False)`, including the
  Hessian-vector product, at 1/3/12 steps per chunk; folded, quadratic and
  nonlinear rows with a quadratic objective, chunk sizes including an empty
  one; gh#1232's shared shape; identical solves; refusals. Mutations caught,
  3 of 3: no keep guard, linear parts dropped, objective not materialized.
- Measurement above; CHANGELOG, `docs/src/python.md`.

**P4. discopt. Done** on discopt branch `claude/charming-heisenberg-tdtwia`
(0e700c0). `TapeNLPEvaluator._build_chunked` makes its builder with
`keep_expressions=False` when `NlProblemBuilder.__text_signature__` names it
(`pounce_builder_tapes_chunks`); an older pounce gets the old call. Its
bit-identical tests (`test_2324_chunked_build.py`, the MINLPLib corpus
included) now run through the taping builder.

Measured inside discopt on #2293's reproducer (`TapeNLPEvaluator` on the
model; `VmHWM` reset after the model is built), N = 8192, B/row, without ->
with the flag:

| | peak RSS | held after | stranded after | in use after |
|---|---:|---:|---:|---:|
| nonlinear | 3660 -> 3581 | 3221 -> 2514 | 1411 -> 704 | 1810 |
| shared | 4068 -> 3562 | 3731 -> 2906 | 1366 -> 539 | 2365 |

At N = 2048 the nonlinear rows gain less (stranded 1379 -> 1209); the shared
rows gain about the same (1578 -> 728).

**The peak is no longer pounce's on nonlinear rows.** Traced at the entry and
exit of `_build_chunked`: the process has already peaked at 3581 B/row before
the build starts, with 1977 resident. Something in discopt's evaluator set-up
before the build holds ~1.6 KiB/row transiently; it was not traced further.
On shared rows the build still sets the peak, and the flag cuts its rise
above the entry point from 2355 to 1855 B/row.

Not a trajectory change. No evaluated number may move, and the differential
tests are the bar.

## Open questions

1. ~~Cross-chunk single references from a Rust caller.~~ Settled by making
   every `Cse` a body (P1).
2. **Should the one-shot `.nl` path use the lowered form too?** One code path
   would make the equivalence hold by construction. But the one-shot path
   decides the gates *before* building either tape (gh#1235), and on #1232's
   reproducer the forms would add a transient about the size of the hybrid
   tape. Keep it separate until that is measured.
3. ~~`max_tape_n` and scratch sizing.~~ Settled in P2: read off each flat
   tape as its chunk is lowered.
4. **Recursion depth.** Lowering recurses like `build_recursive`, and replay
   recurses once per level of body nesting. Both must run on `pounce-py`'s
   deep stack, as the build does now.

[jkitchin/pounce#1263]: https://github.com/jkitchin/pounce/pull/1263
