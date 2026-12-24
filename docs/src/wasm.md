# WebAssembly: POUNCE in the Browser

POUNCE's default build is pure Rust — no C, no Fortran, no BLAS to link —
so the entire solver compiles to WebAssembly and runs in a browser tab:
the AMPL `.nl` reader, the reverse-mode AD tape, the sparse LDL^T
factorization, and the interior-point algorithm. Nothing is sent to a
server.

Two pages ship with the docs, both published from `main` and both running
the solver locally in your tab:

- **[/demo](https://jkitchin.github.io/pounce/demo/)** — drop a `.nl` file
  on the page, see what is in the model, solve it, download the solution.
- **[/demo/python](https://jkitchin.github.io/pounce/demo/python/)** — write
  a **Pyomo** model in Python and solve it, via
  [Pyodide](https://pyodide.org).

To run them from a checkout:

```sh
rustup target add wasm32-wasip1               # once
crates/pounce-wasm/build.sh --serve           # the .nl page,   :8000
crates/pounce-wasm/build.sh --serve-python    # the Python page, :8000
```

Or `make wasm` to build the module without serving anything.

## Hosting it

Each page is a static directory (`crates/pounce-wasm/web/` and
`crates/pounce-wasm/web-python/`) — deploying either is a copy. Neither
needs a special server: no threads means no
`SharedArrayBuffer`, so none of the `Cross-Origin-Opener-Policy` /
`Cross-Origin-Embedder-Policy` headers that thread-enabled wasm requires,
and every URL the page fetches is relative, so it works under any base
path. If a host serves `.wasm` as something other than `application/wasm`,
the page falls back from streaming compilation to a buffered
`WebAssembly.instantiate` on its own.

GitHub Pages is what this repository uses: `.github/workflows/docs.yml`
builds the module and stages the two directories into the docs site at
`/demo/` and `/demo/python/`, so both ship with every docs deployment from
`main`. They are version-independent — one live build each, not one per
archived release tag.

## What you get

Dropping a model shows the problem summary POUNCE derives while building
its evaluator — sizes, degrees of freedom, how many rows are equalities,
how much of the model is nonlinear, Jacobian and Hessian sparsity, and how
the variable bounds break down. Solving streams the usual iteration table
into the page (that really is the solver's stdout) and reports the exit
status, KKT residuals, evaluation counts, and the solution vector next to
the `.col` / `.row` names when you drop those alongside the `.nl`.

Solve options are `ipopt.opt`-format text — the same option names the CLI
and the Python API take.

Three downloads come off a finished solve:

| Download | What it is |
| --- | --- |
| `.sol` | An AMPL solution file — byte-identical to what `pounce model.nl` writes, including the `ipopt_zL_out` / `ipopt_zU_out` reduced-cost suffixes. AMPL and Pyomo read it back. |
| CSV | One row per variable and per constraint: name, value, bounds, multiplier. |
| log | The solver output, as printed. |

The `.sol` and CSV are formatted inside wasm from the full solution, not
from the table on screen — the page truncates long vectors at 2,000 rows to
stay renderable, and a download that stopped there would be worse than none.

Dropping a new file resets everything: the page throws away its worker and
starts a fresh wasm instance, so no parsed model, solver state, or grown
heap carries from one file into the next.

## The Python page

Pyodide supplies CPython compiled to WebAssembly, and there are three ways to
reach the solver from it. A script picks one by what it imports; neither is
installed until a run asks for it.

`import pounce` is the `pounce-solver` package itself, built for emscripten
and installed by `micropip` — the same API as a local install, running inside
Pyodide's own wasm instance, so callbacks are called during the solve rather
than marshalled through a file:

```python
import numpy as np
import pounce

res = pounce.minimize(
    lambda x: (1 - x[0]) ** 2 + 100 * (x[1] - x[0] ** 2) ** 2,
    np.array([-1.2, 1.0]),
    constraints=[{"type": "ineq", "fun": lambda x: 1.0 - x @ x}],
)
print(res.message, res.x)
```

`import pounce_browser` takes the Pyomo route instead: `micropip` installs
Pyomo (a `py3-none-any` wheel — nothing to build), you write an ordinary
Pyomo model, and:

```python
from pyomo.environ import *
import pounce_browser

m = ConcreteModel()
m.x = Var([1, 2], initialize=0.5, bounds=(-10, 10))
m.circle = Constraint(expr=m.x[1]**2 + m.x[2]**2 == 1)
m.obj = Objective(expr=m.x[1])
m.dual = Suffix(direction=Suffix.IMPORT)

res = pounce_browser.solve(m, options="print_level 5")
print(res.status, value(m.x[1]), m.dual[m.circle])
```

`solve()` writes the model with Pyomo's own NL writer, hands the `.nl` text
to the POUNCE wasm module, and loads the returned `.sol` back onto the
model, so `x.value` and `model.dual[c]` read exactly as after a local solve.
Variables and rows are matched by the writer's own ordering
(`NLWriterInfo.variables` / `.constraints`), so the mapping cannot drift
from the file it just wrote — `crates/pounce-wasm/tests/pyomo_roundtrip.py`
pins that with a model whose optimum and multipliers are known in closed
form, and CI runs it on every PR with Node standing in for the browser.

`import pyomo_pounce` runs pyomo-pounce on the `pounce` package, so a Pyomo
model gets its declared-parameter sensitivity in the browser:

```python
import pyomo.environ as pyo
from pyomo_pounce import declare_sens_param, sens_jacobian

m = pyo.ConcreteModel()
m.demand = pyo.Param(initialize=10.0, mutable=True)
m.d = pyo.Var()
m.set_d = pyo.Constraint(expr=m.d == m.demand)
m.x = pyo.Var([1, 2], bounds=(0, None), initialize=5.0)
m.meet = pyo.Constraint(expr=m.x[1] + m.x[2] == m.d)
m.cost = pyo.Objective(expr=2*m.x[1] + 0.1*m.x[1]**2 + 3*m.x[2] + 0.05*m.x[2]**2)
declare_sens_param(m.demand)

pyo.SolverFactory("pounce").solve(m)
print(sens_jacobian(m.x[1], wrt=m.demand))   # 1/3
```

The solve and every sensitivity call run in Pyodide's own wasm instance, as
on a desktop. A solve without declarations takes the same in-process path,
since Pyodide cannot start the `pounce` executable; a model with
`Complementarity` components is refused there, and the `import
pounce_browser` route solves it instead. The route installs numpy,
the wheel and pyomo-pounce without their dependencies, and Pyomo. scipy and
pandas are not loaded, because pyomo-pounce uses neither on this path.

`import matplotlib` is another on-demand install, orthogonal to the routes:
the worker sets `MPLBACKEND=AGG` before anything imports matplotlib, since
Pyodide's interactive backends draw into the DOM and a worker has none, and
replaces `plt.show()` with a function that saves every open figure to a PNG
and posts it to the page. Figures still open when a script ends are flushed
too, including when it ends by raising. They arrive as `<img>` elements below
the output, so they are pictures rather than interactive canvases.

The script box is a small editor — Python highlighting, line numbers,
Tab/Shift-Tab indent, indentation carried across Enter — built from a
highlighted `<pre>` behind a transparent `<textarea>` so the caret and undo
stay native. No editor library: a CDN dependency would be absent in exactly
the offline setup `?pyodide=` exists for.

Two wasm runtimes are in play — Pyodide's CPython and POUNCE — with separate
memories; all that crosses between them is `.nl` text one way and JSON plus
`.sol` text the other.

The Pyomo route is the one that stays available with no wheel deployed, and
it is how a Pyomo model reaches POUNCE without a translation layer — but it
is Pyomo's modelling surface, not POUNCE's own Python API, and the model
reaches the solver as a file, so there are no Python callbacks mid-solve.
That is what `import pounce` is for.

The emscripten wheel is built by `crates/pounce-wasm/build-wheel.sh` and
staged into `web-python/wheels/` beside a manifest naming it and recording
the Pyodide and emscripten versions it was compiled against. A wheel is valid
for exactly one Pyodide build: the worker compares the manifest against its
own pin and says so in those words, rather than letting `micropip` report the
skew as a missing package. The script pins Pyodide, pyodide-build,
emscripten, the Rust nightly, and the wasm-exception-handling sysroot
together, and refuses to run against an emsdk that is not the one
`pyodide xbuildenv install-emscripten` produces — Pyodide patches
emscripten's side-module export check, and without that patch emscripten
cannot link any Rust side module at all. Rebuild the wheel whenever the
Pyodide pin moves; `build-wheel.sh --check` verifies a staged one.

The page needs the network for its first load — Pyodide from a CDN, about
13 MB with a route installed, another ~9.5 MB if a script plots, cached
afterwards. Self-host everything and
pass `?pyodide=…&pyomo=…&pounce=…` to avoid it entirely; see
`crates/pounce-wasm/web-python/README.md`. The solve itself is local either
way.

## Numerical parity with the native build

The wasm module runs the same solver code as the native CLI, and since
gh#960 it runs the same *driver* too: the restoration phase and the
second-opinion ladder are wired in exactly as the CLI, the C interface and
the Python frontend wire them.

Before that fix the shim had no restoration phase, so any solve whose line
search asked for one stopped immediately with `RestorationFailed` and
`restoration_calls = 0` — PGLib `case6468_rte` at iteration 54, the exact
iteration where the CLI enters restoration and goes on to solve. The parity
table that used to stand here did not see it, because it compared the shim
compiled to wasm against *the same shim* compiled natively: both lacked
restoration, so they agreed. Parity is measured against `pounce model.nl`
now.

Over the 52 fixtures in `crates/pounce-cli/tests/fixtures` that the CLI
routes to the NLP arm, same default options, native `aarch64-apple-darwin`
CLI vs `wasm32-wasip1` under Node:

- before gh#960: status or iteration count differed on 15 of 52
- after: identical status and iteration count on 48 of 52

The four that still differ all reach the same optimum; only the iteration
count moves (`pooling_rt2stp` 184 vs 109, `cresc4` 68 vs 69,
`scaled_feasible_a` 20 vs 22, `deb7` 131 vs 147). `case6468_rte`
(49 734 × 75 002) matches the CLI exactly — 146 iterations, 3 restoration
calls, objective 2 069 730.14512.

**Why wasm32 is not bit-identical to native.** It is the same source, and
the arithmetic in it agrees: `pow`, `exp`, `sin`, `sqrt` and `mul_add` are
bit-identical between the two targets, as is scalar code including a plain
dot product. The factorization is not. A fixed 4 000 × 4 000 sparse
symmetric matrix, factored and solved through the same FERAL version on
both targets, gives solutions one ulp apart. It is not parallelism —
native is byte-identical with FERAL's internal threading forced on or off
— and not the wasm SIMD proposal, since `-C target-feature=+simd128` does
not change the result: `pulp`, which dispatches FERAL's kernels, has no
wasm backend, so wasm runs scalar lanes where aarch64 runs NEON `f64x2`.
Both results are backward-stable; an interior-point trajectory is simply
free to amplify the difference.

`deb7` is the worked example, and the reason it now solves. It follows the
native trajectory for 83 iterations, diverges by one ulp in `inf_du` at
iteration 84, and used to end `Error_In_Step_Computation` at 160. That
status opened no second-opinion ladder, although `mu_strategy=adaptive`
recovers this exact failure; it opens one now, and the same binary reaches
the native optimum in 131 iterations. So a browser solve whose trajectory
the target's rounding has walked into a bad region now gets the same
second opinion every other frontend gets.

The other 45 fixtures are convex LPs, QPs and QCQPs that the CLI hands to a
specialised engine (`solver_selection=auto`). The wasm shim has no such
routing and always solves with the NLP interior point, so those are not
compared here.

Speed is what you would expect from wasm. Solver-internal wall time, same
build, same code path, native `x86_64` vs `wasm32-wasip1` under Node:

| model | n × m | native | wasm | ratio |
| --- | --- | --- | --- | --- |
| `pooling_rt2stp` | 46 × 72 | 9.9 ms | 40 ms | 4.0× |
| `jit1` | 25 × 32 | 8.1 ms | 43 ms | 5.3× |
| `airport` | 84 × 42 | 20 ms | 80 ms | 4.1× |
| `autocorr_bern55-06` | 56 × 1 | 50 ms | 101 ms | 2.0× |
| `deb7` | 813 × 897 | 461 ms | 556 ms | 1.2× |

The larger the model, the closer wasm gets: small solves are dominated by
per-call overhead, while big ones spend their time in the sparse
factorization, where the gap narrows. Nothing here is tuned — no SIMD, no
`wasm-opt`.

## How it is put together

| Piece | What it is |
| --- | --- |
| `crates/pounce-wasm` | C-ABI entry points (`pounce_load`, `pounce_solve`, the exporters), bytes in / JSON out |
| `crates/pounce-wasm/web` | the `.nl` page: `index.html`, `app.js`, `worker.js`, `wasi.js` |
| `crates/pounce-wasm/web-python` | the Pyodide page: the editor, plus `pounce_browser.py` — the Pyomo ↔ POUNCE shim — and `wheels/`, the emscripten `pounce-solver` build |
| `crates/pounce-wasm/build-wheel.sh` | builds `pounce-solver` for emscripten and stages it into `web-python/wheels/` |
| `crates/pounce-wasm/build.sh` | builds the module and stages it into both pages; `--studio` builds the two studio modules into `studio/` |
| `crates/pounce-wasm/studio` | `debug-host.js`, the host for the studio modules (live debugger, report, evaluation) |

The target is `wasm32-wasip1`, not `wasm32-unknown-unknown`. WASI gives the
solver a clock (`std::time::Instant::now()` panics on
`wasm32-unknown-unknown`, and POUNCE times every solve) and a stdout to
write its iteration table to. Browsers do not implement WASI, so the page
carries a ~60-line shim, `wasi.js`, which answers `clock_time_get` from
`performance.now()` and turns each `fd_write` into a line in the log pane.
That shim is the entire cost of the approach: no `wasm-bindgen`, no npm, no
build step beyond `cargo build`.

A solve is one synchronous call into wasm that can run for seconds, so the
module lives in a web worker and the page stays responsive.

Payloads cross the boundary as a little-endian `u32` byte count followed by
that many UTF-8 bytes. Reading a length rather than scanning for a NUL
terminator keeps the reader's correctness independent of what is *in* the
payload, and lets a bad pointer or length be reported as exactly that
instead of surfacing later as an unrelated parse error.

## The studio build: debugger, report, evaluation

`build.sh --studio` builds the module with the `studio` feature, for a front
end that wants to look inside a solve rather than only run one. Every build
exports these (the `.nl` page just does not use them yet):

| Export | Returns |
| --- | --- |
| `pounce_options_catalog()` | every registered option: type, default, bounds, valid values, category, short and long description |
| `pounce_solve_report()` | the last solve's `pounce.solve-report/v1` document, per-iteration rows included — the JSON `pounce model.nl --json` writes |
| `pounce_eval(json)` | objective, gradient, constraints and Jacobian triplets at a point |
| `pounce_eval_slice(json)` | objective and constraints on a grid in two variables through a point |

and the `studio` feature adds:

| Export | Returns |
| --- | --- |
| `pounce_debug_solve(opts)` | a solve under the [JSON debugger](debugger.md#the-json-protocol), the protocol on stdout and commands on stdin |
| `pounce_analyze()` | `pounce-studio-core`'s analysis of the last report: findings with their glossary entries, stalls, restoration windows, the convergence trace |
| `pounce_glossary()` | the log-column, finding and citation glossary |

The debugger reads each command with a blocking line read, which a page
cannot do. `pounce-studio-debug.wasm` is therefore the module after
Binaryen's Asyncify pass: when no command is waiting, `fd_read` unwinds the
wasm stack into JavaScript, and the next command rewinds it into the same
read, so the solve stays suspended at the pause between clicks. No threads,
no `SharedArrayBuffer`, and so no cross-origin-isolation headers, which
would stop the page loading Pyodide or anything else from a CDN. The
debugger defaults to [inline artifacts](debugger.md#inline-artifacts-artifacts-inline)
there, since `viz` has no file to write and no viewer to launch, and `ask
--prompt-only` hands the prompt to a model of the page's own.

Asyncify instruments every function that can reach the read, and the
debugger hook is an indirect call inside the iteration loop, so it slows
the whole solve, not just a paused one: deb7 (5 interleaved solves each)
takes 1000 ms (sd 96) without the pass and 1617 ms (sd 253) with it. So the
build stages two modules: `pounce-studio.wasm` for solving and
`pounce-studio-debug.wasm` for debugging. `studio/debug-host.js` drives
either (`canDebug` says which) and is what
`tests/debug_protocol.mjs` runs end to end in Node.

## Limitations

- **Single-threaded.** No threads are spawned; rayon-parallel paths run
  serially. Results are unaffected.
- **Run FBBT first.** The first solve without
  `presolve_fbbt yes` frees the model's expression trees, which are a large
  part of its memory. FBBT reads them, so a later solve that asks for it
  returns an error; load the model again and solve with FBBT first.
- **No AMPL imported functions.** A model that calls compiled-C external
  functions (`funcadd_ASL` — IDAES property packages, for instance) needs a
  dynamic loader the browser sandbox does not provide. The summary flags
  such a model rather than failing mysteriously mid-solve.
- **No HSL.** The optional `ma57` backend links Fortran; the wasm build
  uses the default FERAL backend, like any stock `cargo build`.
- **2.4 MB module**, about 800 kB gzipped over the wire.

## Embedding it in your own page

`crates/pounce-wasm` is a thin shim you can copy or fork. The ABI is four
exports — allocate, load, solve, free — and every payload is JSON:

```js
const summary = fromWasm(wasm.pounce_load(nlPtr, nlLen, 0, 0, 0, 0));
const result  = fromWasm(wasm.pounce_solve(optsPtr, optsLen));
const solFile = fromWasm(wasm.pounce_solution_sol());   // AMPL .sol text
const csv     = fromWasm(wasm.pounce_solution_csv());   // every row
```

Both entry points catch panics and return `{"error": …}`, so a malformed
model cannot trap the instance. See `crates/pounce-wasm/web/README.md` for
the full walkthrough and `crates/pounce-wasm/tests/smoke.mjs` for a
headless (Node) driver of the same ABI.

## Following a solve as it runs

With `wasm_iterate_callback yes` in the options, `pounce_solve` calls a host
function once per iteration, iteration 0 included. The module imports it as
`iterate` from module `pounce`:

```text
(import "pounce" "iterate"
  (func (param $iter i32) (param $restoration i32)
        (param $objective f64) (param $inf_pr f64) (param $inf_du f64)
        (param $mu f64) (param $alpha_pr f64) (param $alpha_du f64)
        (param $x_ptr i32) (param $x_len i32)
        (result i32)))
```

The objective is in the model's own units and sense, the value the result
reports. `inf_pr`, `inf_du`, `mu`, `alpha_pr` and `alpha_du` are the columns
of the iteration log. `x_ptr` points at `x_len` doubles in the module's
memory. They are the current x in the `.nl` file's variable order and units,
the coordinates of the `.sol` primal block, with presolve and scaling mapped
back as the `.sol` writer maps them. The module overwrites them at the next
call, so a host that keeps x copies it. An iteration of the restoration phase
has no point in those coordinates, so its call passes `restoration = 1`, a
NaN objective and an empty x (`x_ptr = 0`, `x_len = 0`). A nonzero return
stops the solve, which ends with status `UserRequestedStop` at the point it
had reached.

`wasm_iterate_callback_every k` makes the call only at iterations that are a
multiple of `k`. With `wasm_iterate_callback no`, the default, the module
makes no call and the solve is unchanged. A solve the second-opinion ladder
re-solves calls the host again for each re-solve, with the iteration numbers
starting over.

Every module imports the function whether or not a solve calls it, so every
host has to provide it. `wasi.js` does, as a function that returns 0 unless
`createWasi` is given an `onIterate` hook. The hook receives the statistics
and a copy of x, and returning `true` stops the solve:

```js
const wasi = createWasi(onStdout, {
  onIterate: ({ iter, restoration, objective, inf_pr, x }) => {
    plot(iter, objective);
    return false;
  },
});
```

The `.nl` page plots the objective this way, and
`crates/pounce-wasm/tests/iterate_callback.mjs` tests the call in Node. The
CLI and the native Python and C interfaces refuse both options, since they
make no such call. Python and C have their own intermediate callbacks.
