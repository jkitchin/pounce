# How POUNCE solves a model

An interactive map of the path a model takes through POUNCE: from the `.nl`
file (or a Python, C, Julia, CasADi or Pyomo model) to the answer and the
status it reports. Each box is a real step in the code.

- **Hover** a box to see what it does. The note stays beside the box while you move the pointer into it, so you can click its source, docs or open-sheet links.
- **Click** a box for its source code, the options that steer it, the docs that
  explain it, and the statuses it can end with. A box marked **open ▸** leads
  into its own sheet; the path at the top takes you back out (so does `Esc`).
- **`</>`** on a box opens its source on GitHub, at the commit these docs were
  built from.

<link rel="stylesheet" href="flowsheet/flowsheet.css">
<div id="flowsheet-app" data-src="flowsheet/flowsheet.json">
<p><em>Loading the flowsheet… it needs JavaScript.</em></p>
</div>
<script src="flowsheet/flowsheet.js"></script>

## Following your own solve

Run your model with a JSON report:

```bash
pounce model.nl --json-output report.json
```

Then press **Load solve report…** above (or drop the file onto the diagram).
The boxes your solve went through light up, on every sheet: which engine
routing chose, whether restoration ran, whether the `mu_strategy_fallback` or
the second-opinion ladder re-solved it, what the complementarity driver did.
Load a second report as **B** to compare two runs. Boxes lit in green were on
both paths, blue only on A's and orange only on B's, so a change of option or
of version shows up as the boxes where the two paths part.

A box lights up only where the report records enough to say so. Boxes with no
such field stay neutral rather than guess. The rules each box uses are listed
in its panel. See [JSON solve report](json-output.md) for what a report holds.

## Asking "what if?"

**What if I set…?** lists the options that choose between branches, such as
`solver_selection`, `algorithm` and `mu_strategy`. Pick a value and the
branches it rules out fade, with everything only reachable through them.
**Highlight a status** marks every box that can end a solve with that status,
and every sheet that contains one. Use it to see where, say,
`RestorationFailed` or `SearchDirectionBecomesTooSmall` can come from.

## What this map is and is not

It is a map of the code's structure, written by hand and checked against the
code on every build: each source link, option name, documentation link and
status on it is verified to exist, so a renamed function breaks the build
rather than the map. The descriptions are summaries. The code, the
[algorithm](algorithm.md) page and the [options](options.md) reference are
the authority on details. It shows the paths POUNCE *can* take; which one a
given model takes depends on the model, which is what the report overlay is
for.
