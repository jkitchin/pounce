# The solve flowsheet manifest

`docs/src/flowsheet.md` draws an interactive flowsheet of how POUNCE gets from a
model to an answer. Its content lives here, one TOML file per sheet under
`sheets/`. `scripts/build-flowsheet.py` reads them, resolves every code anchor
to a line, pins the GitHub links to the commit being built, and writes
`docs/src/flowsheet/flowsheet.json`, which the page loads. That JSON is
generated, not committed: `make book`, `make book-site` and
`scripts/build-versioned-docs.sh` all run the script, and
`make flowsheet-check` (also in CI) fails when an anchor, a sheet link, a docs
page or an option name stops resolving. A diagram that silently drifts from the
code is worse than none.

The audience is a **user** who wants to understand what happens to their model:
write descriptions for someone who knows optimization but not this codebase.
Say what the step does, what it decides, and what the user can see or change.

## A sheet file

```toml
id = "nlp"                       # unique; the file is sheets/<id>.toml
title = "Interior-point NLP solve"
summary = """One or two sentences shown above the sheet."""
direction = "TB"                 # optional: TB (top to bottom, default) or LR

[[node]]
id = "adapter"                   # unique within the sheet
label = "TNLP adapter"           # short: it is drawn in the box (<= ~28 chars)
kind = "step"                    # see kinds below
desc = """What it does, in 1-4 sentences of plain language."""
code = ["crates/pounce-nlp/src/tnlp_adapter.rs::TNLPAdapter"]  # file::symbol
docs = ["options.md#fixed_variable_treatment"]                 # docs/src page[#anchor]
options = ["fixed_variable_treatment"]                         # registered option names
ipopt = "IpTNLPAdapter.cpp"      # optional: the upstream Ipopt counterpart
issues = [450]                   # optional: GitHub issue / PR numbers
sheet = "iteration"              # optional: clicking the node opens this sheet
exits = ["SolveSucceeded"]       # optional: ApplicationReturnStatus variants it can return
trace = ["solution.engine == 'nlp'"]  # optional: lit by a solve report when ALL hold
rank = 2                         # optional: force the column (0-based)

[[edge]]
from = "adapter"
to = "init"
label = "x0, bounds"             # optional, short
when = "a plain-language condition"    # optional, shown in the tooltip
option = "solver_selection"      # optional: the option that gates this edge...
values = ["auto", "nlp"]         # ...and the values under which it is taken
kind = "normal"                  # normal | retry | fail | optional
```

### Node kinds

| kind | meaning | drawn as |
|---|---|---|
| `input` | where a model enters | rounded, accent |
| `step` | a processing step | box |
| `decision` | a branch on a condition | diamond-ish |
| `engine` | a solver arm (usually has `sheet`) | bold box |
| `retry` | a re-solve or fallback | dashed box |
| `exit` | where an answer or a status leaves | rounded, ends a path |
| `data` | an artifact (report, `.sol`, factor) | parallelogram |

### Code anchors

`path::Symbol` where `Symbol` is a `fn`, `struct`, `enum`, `trait`, `const`,
`static`, `type`, `mod` or `macro_rules!` name defined in that file. Use
`path::Type::method` for a method: the script finds the `impl` block for
`Type`, then `fn method` inside it. A bare `path` links the whole file. The
first anchor is the node's main link; list up to four.

### Trace rules

A node lights up when a loaded solve report (`--json-output`, schema
`pounce.solve-report/v1`, see `schema/solve-report-v1.md`) satisfies every
condition in `trace`. A condition is `<path>`, true when the field is present
and not null, false, 0 or empty, or `<path> <op> <literal>` with `op` one of
`== != > >= < <= in`. Paths are dotted (`statistics.restoration_calls`);
literals are JSON or single-quoted strings (`'nlp'`, `['cvx-qp','qp-active-set']`).
Leave `trace` out where no report field tells you; never guess a field name.
