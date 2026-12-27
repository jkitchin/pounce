#!/usr/bin/env bash
# Trajectory sweep over the CLI fixture corpus.
#
# Runs every fixture in crates/pounce-cli/tests/fixtures and records status,
# objective AND iteration count, one line per model, sorted and diffable.
#
# WHY THIS EXISTS (pounce gh#592, and gh#544 before it). The CLI test suite
# asserts *status* and *objective*. It does not assert trajectory length, and
# a change to the step computation can leave both of those untouched while
# taking four times as many iterations to get there. That is exactly what
# gh#544 did to pooling_rt2stp -- 206 -> 812 iterations -- and nothing in the
# suite could see it; it surfaced three days before the 0.10.0 release as a
# wall-clock timeout, was misattributed, and the cap was raised. The defect it
# was a symptom of shipped, and came back as gh#592.
#
# So: any change that reroutes WHICH correction the solver reaches for, or
# reorders/rescales the steps it takes, needs this sweep. "It cannot produce a
# wrong answer" is not the relevant safety property -- trajectory changes are
# invisible to the answer.
#
# TWO LEGS, BOTH RUN BY DEFAULT (pounce #677). Every fixture is swept twice:
# once on the default exact-Hessian path, once with
# `hessian_approximation=limited-memory`. The L-BFGS leg exists because this
# corpus ran exact-Hessian only, and that blind spot shipped a wrong default
# for the L-BFGS initial Hessian scalar: `limited_memory_initialization` was
# registered and never read, so every limited-memory solve used `scalar2`
# where Ipopt uses `scalar1`. The unit tests could not see it -- they check
# that `initial_hessian_scalar` computes each formula correctly, which is
# true either way, and nothing asserted which formula was SELECTED. The
# corpus could not see it either, because it never ran the path at all.
#
# The L-BFGS leg is not exotic coverage. Both the Python frontend and the
# CasADi plugin switch to `limited-memory` on their own whenever no exact
# Lagrangian Hessian is available, so it is what an embedder gets by
# default -- reached without any user ever typing the option.
#
# THE CONVEX ARM IS COVERED. DO NOT SKIP THIS SWEEP FOR A CONVEX-PATH CHANGE.
# Both legs run at the default `solver_selection=auto`, and `auto` routes to
# the most specialized engine it can, so the corpus splits three ways: 37
# fixtures reach the convex QP interior-point, 5 the convex QCQP conic
# interior-point, and 37 the NLP filter line-search. Forty-two of seventy-nine
# fixtures never touch the NLP arm at all. (Counted off the engine column of a
# run on `fdea82b5`; recount it there rather than trusting this line, the split
# moves whenever a fixture is added.)
#
# This is written in capitals because the reasoning it refutes has already
# shipped once. gh#760: `4c02817d` applied `bound_relax_factor` on the convex
# arm and justified not sweeping with "this is a trajectory change on the
# convex path, not the NLP path, so scripts/sweep-fixtures.sh does not cover
# it", substituting an objective-parity check over the convex corpus. Objective
# parity cannot see a trajectory change -- that is the entire premise of this
# script -- and the sweep was never blind: run across that commit it moves
# about thirty fixture-legs and flips `scaled_feasible_a` on the lbfgs leg from
# `MaximumIterationsExceeded`/199 to `SolveSucceeded`/69. The signal was there
# for the asking.
#
# WHAT THE CORPUS STILL CANNOT TELL YOU is magnitude on models the size of
# the benchmark suite's. A moved convex line is a signal to go measure
# `benchmarks/qp`, not a bound on what you will find there: the largest
# fixture here is 813 variables and the QP suite reaches 93 263 (BOYD2).
#
# What it CAN now tell you is that the bound relaxation is expensive on a
# degenerate model, which is the specific thing it could not in 2026-08.
# Nothing in the corpus predicted `4c02817d`'s 4.4x on the Maros-Meszaros
# QSCFXM family (38 -> 168) because no convex fixture in it was one on which
# relaxing the box costs anything: swept twice, default vs
# `bound_relax_factor=0`, the convex lines moved by tens of percent in both
# directions and the largest well-posed one (`lp_degen2`) moved 18 -> 15.
# `convex_qp_qscfxm1` is QSCFXM1 itself and moves 131 -> 30 on both legs, so
# the magnitude class is now IN the diff a reviewer reads (gh#760).
#
# THE SECOND-OPINION COLUMN (gh#850). Each line records what the
# second-opinion ladder did: `-` for the ordinary case where the verdict
# opened no ladder, `kept(n),tot=N` when n rungs ran and the original verdict
# survived them all, `<rung>@<base status>/<base iters>,tot=N` when a rung
# was promoted, and `proved(<how>)` when presolve proved the model infeasible
# and no rung ran (gh#1277). A sweep against a binary older than that shows
# `-` where this one shows `proved(...)`, for that reason alone. `tot` is always the whole cost -- base solve plus every rung.
#
# It is here because without it a *lost* solve reads as a large speed-up.
# When the base solve fails and a rung recovers it, the JSON's `status` and
# `iteration_count` both become the promoted rung's, and nothing else says the
# base solver failed. `square_flowsheet_resto` is the case: `v0.10.0`'s base
# solver converged in 116 iterations, HEAD's does not converge at all
# (`RestorationFailed` at 131), and the answer comes from a rung added in the
# same release that promotes at 54 -- so this sweep reported `116 -> 54`, a 2x
# win, for a fixture that had lost its baseline solve. Bisected to `2c4f25f1`.
#
# The cost is understated on the same line: `it=` is the promoted rung's count
# alone, so the fixture's true cost is `131 + 54`, 3.4x what `it=` says. The
# `2nd=` column carries both halves.
#
# THE mu= COLUMN (gh#1042 C1). The same blind spot one mechanism over:
# `mu_strategy_fallback` (pounce#138/#748) re-solves under the opposite
# `mu_strategy` after an Acceptable / MaxIter first attempt and promotes the
# re-solve on `Solve_Succeeded`, and then `it=` (and the JSON's
# `restoration_calls`) are the RE-SOLVE's alone. `-` when no retry ran;
# `<retry mu_strategy>@<first status>/<first iters>,tot=N` when the re-solve
# was promoted; `kept(<retry mu_strategy>:<retry status>/<retry iters>),tot=N`
# when it ran and lost (then `it=` is the first attempt's). Read from the
# JSON's `statistics.mu_strategy_fallback`; a binary predating the field
# reads `-` everywhere, so a promoted fallback on it is invisible. gh#1042's
# R2b is the case: `pooling_rt2stp` exact went Solve_Succeeded/492 to
# Solved_To_Acceptable_Level/494 on the first attempt, and this sweep
# reported `492 -> 109`, the fallback's count. To diff against a sweep taken
# before the column existed, drop it first: `sed -E 's/ mu=[^ ]+ +/ /'`.
#
# THE ENGINE COLUMN (gh#760). Each line records which engine solved the model.
# Status, objective and iteration count can all three be unchanged while a
# model silently changes arms -- the JSON report does not name the engine, so
# before this column a routing regression left no trace in the diff. A line
# whose only moving field is the engine is a routing change and is exactly as
# reportable as a moved iteration count.
#
# THE q= COLUMN (gh#857). Successful linear-solver quality escalations over the
# whole solve, restoration sub-solves included. Same argument as the engine
# column, one level down: an escalation changes WHICH PIVOTS the factorization
# takes and, with the FERAL backend, never steps back down, so it governs every
# later factorization in the solve -- a restoration sub-solve's included. Status,
# objective, iteration count and engine can all be unchanged while that differs.
# gh#857 is the case for the column: the escalation rung costs
# square_flowsheet_resto both legs and buys iterations on deb7 and
# pooling_rt2stp, and none of it was visible in a report until this field
# existed -- the regression had to be found by instrumenting a build.
#
# A baseline binary predating the field reports no escalations, so against one
# the column reads 0 everywhere; those lines move by exactly one field, which
# is the intended signal and not a regression.
#
# THE cc= COLUMN, AND THE cc: LINES. The corpus's own `mpcc_*` fixtures
# write their pairs as product rows, so they solve as plain NLPs and never
# reach `pounce_restoration::mpcc_driver`; a change to the driver or to
# `pounce_algorithm::mpcc` diffed this sweep empty by construction (the
# nearly-biactive branch re-solve did). The declared-pair fixtures in
# `tests/fixtures_mpcc/` are swept too, on lines named `cc:<fixture>`, and
# each carries one more field:
#   cc=<reported>/<class>,n=<lowered solves>,tot=<their iterations>,
#      nr=<largest min(|G|,|H|) at the reported point>,pol=<-|taken|kept>,
#      esc=<branch NLPs that moved the point off a non-B-stationary one>
# On those lines `it=` is the reported lowered solve's count alone and `tot`
# is what the run cost; `status` is the reported solve's, and says nothing
# about the pairs -- `nr` does. The column appears only on reports that carry
# a `complementarity` block, so every other line is unchanged and a baseline
# from before it still diffs cleanly; the cc: lines themselves are new.
# `nr` and `pol` read `-` on a binary predating those report fields, so
# against one every cc: line moves in them and nowhere else. A trailing
# `,lift=<k>` appears only when the driver lifted k pairs' rows into
# variables (`complementarity_lift`, gh#1136): the product rows were then
# `G·w`, a different formulation of the same model. One fixture reaches it
# at the default: `cc:design_cent_3` (MacMPEC), whose three paired rows are
# exactly as wide as `auto`'s threshold, reads `,lift=3` on the exact leg.
# The lbfgs leg does not lift (`auto` is exact-Hessian only). Every other fixture's
# rows are narrower, so for a lift change also sweep a second time with
# `complementarity_lift=yes` appended, and measure MacMPEC, where `auto` lifts
# on 30 models. Pyomo-built models (the data-root suites, `relu_nn`
# included) are never lifted: `mpec.nl` already writes them that way.
# This is not the driver's benchmark: eight small models cannot measure
# magnitude, which the declared-pair corpora (MacMPEC, the data-root OPF
# suites; CLAUDE.md) still must.
#
# Usage:
#   scripts/sweep-fixtures.sh <pounce-binary> <outfile> [extra solver opts...]
#
#   git stash && cargo build --release && cp target/release/pounce /tmp/p-base
#   git stash pop && cargo build --release
#   scripts/sweep-fixtures.sh /tmp/p-base            /tmp/base.txt
#   scripts/sweep-fixtures.sh target/release/pounce  /tmp/new.txt
#   diff /tmp/base.txt /tmp/new.txt
#
# Output lines are prefixed with the leg (`exact` / `lbfgs`) so one file
# covers both and stays sorted and diffable. Extra solver opts, if given,
# apply to both legs.
#
# An empty diff is the expected result for a change that is not meant to move
# the corpus. Every line that does move should be explainable before merge --
# not after a user reports it.
set -uo pipefail

# `timeout` bounds each fixture's solve. Without it every solve fails to start,
# every line reads NO_JSON, and a diff of two such runs is empty without having
# tested anything (macOS ships no `timeout`; coreutils provides one).
command -v timeout >/dev/null || {
  echo "sweep-fixtures.sh: needs timeout(1) (macOS: brew install coreutils)" >&2
  exit 2
}

BIN="${1:?usage: sweep-fixtures.sh <pounce-binary> <outfile> [opts...]}"
OUT="${2:?usage: sweep-fixtures.sh <pounce-binary> <outfile> [opts...]}"
shift 2

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FX="$ROOT/crates/pounce-cli/tests/fixtures"
[ -d "$FX" ] || { echo "no fixture dir at $FX" >&2; exit 2; }
# Declared-pair fixtures: the only ones that reach the complementarity driver
# (see THE cc= COLUMN above). Optional so the script still runs on a checkout
# that predates the directory.
FX_MPCC="$ROOT/crates/pounce-cli/tests/fixtures_mpcc"

W=$(mktemp -d)
trap 'rm -rf "$W"' EXIT
: > "$OUT"

# Sweep every fixture under one leg. $1 is the leg name; the rest are
# solver options that define it.
sweep_leg() {
  leg="$1"; shift
  for f in "$FX"/*.nl "$FX_MPCC"/*.nl; do
    [ -f "$f" ] || continue
    n=$(basename "$f" .nl)
    # Keep the two directories' names apart in the diff.
    case "$f" in "$FX_MPCC"/*) n="cc:$n" ;; esac
    # A fixture that hangs must not hang the sweep; it shows up as NO_JSON.
    timeout 300 "$BIN" "$f" "$W/$n.sol" --json-output "$W/$n.json" "$@" \
      > "$W/$n.out" 2>&1
    # Which arm solved it. Preferred from the JSON report's
    # `solution.engine`, which names the engine that produced the VERDICT.
    # The `Selected solver:` banner names the one routing picked, and the two
    # differ exactly where it matters: a convex solve that declines its own
    # result hands the model to the NLP arm (gh #535) long after the banner
    # printed, so scraping the banner reported `cvx-qp` for an answer the NLP
    # arm produced and a reroute left no trace in this diff. The banner
    # remains the fallback for a binary predating the field. An unrecognised
    # engine is reported verbatim rather than bucketed, so a newly added one
    # shows up as a diff instead of hiding under "other".
    eng=$(python3 -c 'import json,sys
try:
    print(json.load(open(sys.argv[1]))["solution"].get("engine",""))
except Exception:
    print("")' "$W/$n.json" 2>/dev/null)
    if [ -z "$eng" ]; then
      eng=$(sed -n 's/.*Selected solver: \(.*\) \[solver_selection.*/\1/p' \
            "$W/$n.out" | head -1)
    fi
    case "$eng" in
      *"QCQP conic"*)  eng=cvx-qcqp ;;
      *"convex QP"*)   eng=cvx-qp   ;;
      *"NLP filter"*)  eng=nlp      ;;
      "")              eng=unknown  ;;
      *)               eng=$(printf '%s' "$eng" | tr ' ' '-') ;;
    esac
    if [ -f "$W/$n.json" ]; then
      python3 - "$W/$n.json" "$n" "$leg" "$eng" >> "$OUT" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
s = d.get("solution", {})
st = d.get("statistics", {})
obj = s.get("objective")
# What the second-opinion ladder did (gh#850). `it=` below is the verdict's
# own iteration count, which on a promotion is the promoted RUNG's alone --
# so without this column a fixture that lost its baseline solve and is now
# only rescued by a retry reads as a large improvement.
so = d.get("second_opinion")
if not so:
    second = "-"
elif so.get("proved_infeasible"):
    # gh#1277: presolve proved the model infeasible, so no rung ran. Spaces
    # become `_` to keep the line's columns.
    second = "proved(%s)" % so["proved_infeasible"].replace(" ", "_")
elif so.get("promoted_by"):
    # `<rung>@<what the base solve said>/<what it cost>,tot=<true total>`.
    # `it=` above is the promoted rung's alone, so both other numbers are
    # invisible without this.
    second = "%s@%s/%d,tot=%d" % (
        so["promoted_by"],
        so.get("base_status", "?"),
        so.get("base_iteration_count", -1),
        so.get("total_iteration_count", 0),
    )
else:
    # Nothing promoted, so `it=` is the base solve's -- but the rungs still
    # ran, and what they cost is invisible without `tot=`.
    second = "kept(%d),tot=%d" % (
        len(so.get("tried", [])),
        so.get("total_iteration_count", 0),
    )
# What the mu_strategy_fallback retry did (gh#1042 C1); see the header.
mf = st.get("mu_strategy_fallback")
if not mf:
    mu = "-"
elif mf.get("promoted"):
    mu = "%s@%s/%d,tot=%d" % (
        mf.get("retry_mu_strategy", "?"),
        mf.get("base_status", "?"),
        mf.get("base_iteration_count", -1),
        mf.get("base_iteration_count", 0) + mf.get("retry_iteration_count", 0),
    )
else:
    mu = "kept(%s:%s/%d),tot=%d" % (
        mf.get("retry_mu_strategy", "?"),
        mf.get("retry_status", "?"),
        mf.get("retry_iteration_count", -1),
        mf.get("base_iteration_count", 0) + mf.get("retry_iteration_count", 0),
    )
# Successful linear-solver quality escalations (gh#857). An escalation
# reroutes the rest of the solve -- FERAL's ladder changes which pivots are
# taken and never steps back down -- so a line that moves ONLY here has
# changed how the KKT systems were factorized while reaching the same
# answer, which is a trajectory change and is reportable as one. Defaults
# to 0 rather than "?" so a baseline binary predating the field reads as
# "did not report any" instead of moving every line in the diff.
# What the complementarity driver did (see THE cc= COLUMN in the header).
# Only on a report that carries the block, so every other line is unchanged.
cc = d.get("complementarity")
ccol = ""
if cc:
    cert = cc.get("certificate") or {}
    nr = cc.get("natural_residual")
    pol = cc.get("polish")
    ccol = " cc=%s/%s,n=%d,tot=%d,nr=%s,pol=%s,esc=%d%s" % (
        cc.get("reported", "?"),
        cert.get("class", "?"),
        len(cc.get("solves", [])),
        cc.get("total_iterations", 0),
        "%.1e" % nr if nr is not None else "-",
        "-" if not pol else ("taken" if pol.get("taken") else "kept"),
        cc.get("escapes", 0),
        # Only when pairs were lifted, so a line from a binary predating the
        # field, or on a model with none, is unchanged.
        ",lift=%d" % cc["lifted"] if cc.get("lifted") else "",
    )
# A convex verdict that the unreduced re-solve refuted: the line shows the
# re-solve's answer, and this what it hides. Only where it happened.
if s.get("replaced_verdict"):
    ccol += " replaced=%s" % s["replaced_verdict"]
print("%-6s %-40s %-9s %-32s it=%-6s q=%-4s 2nd=%-46s mu=%-56s obj=%s%s" % (
    sys.argv[3],
    sys.argv[2],
    sys.argv[4],
    s.get("status"),
    st.get("iteration_count", "?"),
    st.get("quality_escalations", 0),
    second,
    mu,
    "%.10g" % obj if obj is not None else "none",
    ccol,
))
PY
      # Each leg re-uses the same scratch names; a stale json from the
      # previous leg would otherwise be reported as this leg's result.
      rm -f "$W/$n.json"
    else
      printf '%-6s %-40s %-9s NO_JSON\n' "$leg" "$n" "$eng" >> "$OUT"
    fi
    rm -f "$W/$n.out"
  done
}

sweep_leg exact "$@"
sweep_leg lbfgs hessian_approximation=limited-memory "$@"

sort -o "$OUT" "$OUT"
echo "swept $(wc -l < "$OUT" | tr -d ' ') fixture-legs (exact + lbfgs) -> $OUT"
