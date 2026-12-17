#!/usr/bin/env bash
# Combined Rust + Python coverage for pounce.
#
# WHY THIS EXISTS
# ---------------
# `cargo llvm-cov --workspace` instruments and runs only the *Rust* test suite.
# Large parts of pounce are exercised solely through the Python extension
# (`pounce._pounce`) or through the CLI driven by pytest/pyomo. Those paths show
# up as 0% in a Rust-only report, which makes the report actively misleading as
# a "what is under-tested?" signal: it invents gaps that are in fact covered.
#
# `cargo llvm-cov report` cannot fix this on its own — it has no `--object`
# flag, so it can never attribute the extension module's profile data. This
# script therefore drives `llvm-profdata` / `llvm-cov` directly and passes every
# instrumented artifact (Rust test binaries + CLI + the installed .so) as an
# explicit `-object`.
#
# THE ONE RULE: build everything under instrumentation FIRST, then run, then
# report. Rebuilding any artifact between profiling and reporting changes its
# coverage-mapping hash and silently yields a 0% report.
#
# Usage:
#   scripts/coverage-combined.sh              # full run, summary to stdout
#   scripts/coverage-combined.sh --quick      # skip the slow pytest suite
#   COV_OUT=/tmp/cov scripts/coverage-combined.sh
#
# Outputs (under $COV_OUT, default target/coverage-combined):
#   summary.txt   per-file table, all sources
#   core.txt      numerical-core files ranked by uncovered regions
#   lcov.info     for editor/CI consumption
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO" || exit 1
COV_OUT="${COV_OUT:-$REPO/target/coverage-combined}"
PROFDIR="$COV_OUT/profraw"
QUICK=0
[ "${1:-}" = "--quick" ] && QUICK=1

LLVMBIN="$(dirname "$(rustc --print target-libdir)")/bin"
for t in llvm-profdata llvm-cov; do
  [ -x "$LLVMBIN/$t" ] || { echo "FATAL: $t not found in $LLVMBIN"; echo "  rustup component add llvm-tools-preview"; exit 1; }
done

rm -rf "$COV_OUT"; mkdir -p "$PROFDIR"
export RUSTFLAGS="-C instrument-coverage ${RUSTFLAGS:-}"
# No DWARF. Source-based coverage reads the instrument-coverage mapping
# embedded in each binary, not debuginfo, so the report is unchanged without
# it. With the default `debug = 2` the instrumented test build filled 102 GB
# of target/ on a 26.04 runner and left 5 GB free (run 50104524403); runners
# with less room died mid-run with "No space left on device".
export CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0
# `%8m`: each instrumented binary merges into a pool of 8 raw profiles as its
# processes exit, instead of one file per process (`%p`, ~4,400 files a
# run). Measured with it: 617 files, 392 MB at the merge. Merged counts are
# the same; the runtime locks each pool file while merging.
export LLVM_PROFILE_FILE="$PROFDIR/pounce-%8m.profraw"
disk() { echo "    disk: profraw $(du -sh "$PROFDIR" 2>/dev/null | cut -f1), target $(du -sh "$REPO/target" 2>/dev/null | cut -f1), free $(df -h / | awk 'NR==2{print $4}')"
  du -sh "$REPO"/target/*/ "$REPO"/target/debug/{deps,build,incremental} 2>/dev/null | sort -rh | head -6 | sed 's/^/      /'; }

echo "==> [1/5] building instrumented Rust test binaries"
# --no-run so nothing executes before every artifact exists.
#
# `--exclude pounce-hsl` matches ci.yml. That crate FFI-links libcoinhsl, which
# is licensed and absent from CI and from most checkouts, so linking its test
# binary fails. It contributes no coverage either way: without COINHSL_DIR its
# build.rs emits no link directives and the MA57 paths are unreachable. Leaving
# it in made the failure invisible here — the 2>/dev/null below swallows it —
# and silently dropped every OTHER crate's test binary from objects.txt on the
# same cargo invocation.
cargo test --workspace --exclude pounce-hsl --no-run --message-format=json 2>/dev/null \
  | python3 -c '
import json,sys
for line in sys.stdin:
    try: m=json.loads(line)
    except ValueError: continue
    exe=m.get("executable")
    if exe: print(exe)
' | sort -u > "$COV_OUT/objects.txt"
echo "    $(wc -l < "$COV_OUT/objects.txt") test binaries"

echo "==> [2/5] building instrumented CLI + Python extension"
cargo build --workspace --exclude pounce-hsl >/dev/null 2>&1
# Absolute path: cargo's JSON already reports absolute executables, so a
# relative entry here would hand llvm-cov the same object twice.
[ -x target/debug/pounce ] && echo "$REPO/target/debug/pounce" >> "$COV_OUT/objects.txt"

# Stage the instrumented CLI where the pounce package (and, through it, the
# pyomo-pounce plugin) looks for a bundled binary. This has to happen BEFORE
# `maturin develop`, which copies python/pounce/ into site-packages.
#
# Without it the CLI is listed as an -object above but nothing ever executes
# it: pyomo-pounce/tests/conftest.py finds no bundled binary, refuses to trust
# whatever `pounce` happens to be on PATH (gh #403), and skips the suite — so
# every CLI and `.nl` path reports 0% and the report understates in exactly the
# way this script exists to prevent. The conftest docstring recommends this
# staging by hand; doing it here means the measurement no longer depends on
# whether the caller remembered. python/pounce/bin/ is gitignored and is where
# the release workflow stages the binary too.
if [ -x target/debug/pounce ]; then
  mkdir -p python/pounce/bin
  cp target/debug/pounce python/pounce/bin/pounce
fi

(cd python && maturin develop --release 2>&1 | tail -1)
SO="$(python -c 'import pounce._pounce as m; print(m.__file__)')"
echo "$SO" >> "$COV_OUT/objects.txt"
echo "    extension: $SO"

# Run a pytest suite, surfacing which tests failed. Piping straight to
# `tail -1` keeps the output short but hides the FAILED lines, which turns a
# single failure into a full re-run to find out what broke.
run_pytest() {
  local label="$1"; shift
  local log="$COV_OUT/pytest-$label.log"
  "$@" > "$log" 2>&1
  grep -E '^(FAILED|ERROR)' "$log" | sed 's/^/    /'
  tail -1 "$log" | sed 's/^/    /'
}

disk
echo "==> [3/5] running Rust tests"
# Kept, timestamped, and summarized rather than sent to /dev/null. This phase
# takes ~5 min on some runners and 33-49 min on others (every Azure-hosted run
# measured since 2026-11-18, and some AWS ones), which is what pushed the job
# past its time limit; with the output discarded there was no way to tell
# which binaries take the extra time. Exit status is ignored, as before: ci.yml
# is the test gate, this is the measurement.
RUST_TEST_LOG="$COV_OUT/rust-tests.log"
cargo test --workspace --exclude pounce-hsl 2>&1 \
  | python3 -u -c 'import sys, time
for line in sys.stdin:
    sys.stdout.write(f"{time.time():.3f} {line}")' > "$RUST_TEST_LOG"
# Per binary: wall = from its "Running"/"Doc-tests" line to the next one's,
# which includes process start-up and writing its .profraw at exit; in-test =
# the harness's own "finished in". A wide gap between the two points at
# instrumentation overhead rather than at the tests themselves.
python3 - "$RUST_TEST_LOG" <<'PY' | sed 's/^/    /'
import re, sys
# CI sets CARGO_TERM_COLOR=always, so cargo's status words arrive wrapped in
# ANSI escapes ("\x1b[1m\x1b[92m     Running\x1b[0m ..."); without stripping them
# no line matches and the first CI run printed "no test binaries found".
ansi = re.compile(r"\x1b\[[0-9;]*m")
starts, finished = [], {}
for line in open(sys.argv[1], errors="replace"):
    ts, _, text = line.partition(" ")
    text = ansi.sub("", text).strip()
    m = re.match(r"(Running|Doc-tests) (.*)", text)
    if m:
        starts.append((float(ts), m.group(2)))
    m = re.search(r"test result: .*finished in ([\d.]+)s", text)
    if m and starts:
        finished[len(starts) - 1] = float(m.group(1))
if not starts:
    print("no test binaries found in", sys.argv[1]); sys.exit()
end = float(open(sys.argv[1], errors="replace").readlines()[-1].split(" ", 1)[0])
rows = []
for i, (t, name) in enumerate(starts):
    nxt = starts[i + 1][0] if i + 1 < len(starts) else end
    rows.append((nxt - t, finished.get(i), name))
total = end - starts[0][0]
print(f"{len(rows)} test binaries, {total / 60:.1f} min from first to last; slowest by wall time:")
for wall, intest, name in sorted(rows, reverse=True)[:15]:
    it = f"{intest:7.1f}s" if intest is not None else "      -"
    print(f"  wall {wall:7.1f}s  in-test {it}  {name[:110]}")
PY
disk
echo "==> [4/5] running Python + pyomo suites"
if [ "$QUICK" = "1" ]; then
  (cd python && run_pytest python python -m pytest tests/ -q -x -k "problem or minimize")
else
  (cd python && run_pytest python python -m pytest tests/ -q)
  run_pytest pyomo python -m pytest pyomo-pounce/tests -q
fi

disk
echo "==> [5/5] merging $(find "$PROFDIR" -name '*.profraw' | wc -l | tr -d ' ') profraw files and reporting"
"$LLVMBIN/llvm-profdata" merge -sparse "$PROFDIR"/*.profraw -o "$COV_OUT/merged.profdata" || exit 1

OBJARGS=(); while read -r o; do [ -e "$o" ] && OBJARGS+=(-object "$o"); done < "$COV_OUT/objects.txt"
IGNORE='(/\.cargo/registry|/rustc/|/library/std|/tests?/|_test\.rs$)'

"$LLVMBIN/llvm-cov" report "${OBJARGS[@]}" \
  -instr-profile="$COV_OUT/merged.profdata" \
  -ignore-filename-regex="$IGNORE" > "$COV_OUT/summary.txt" 2>/dev/null

"$LLVMBIN/llvm-cov" export "${OBJARGS[@]}" \
  -instr-profile="$COV_OUT/merged.profdata" \
  -ignore-filename-regex="$IGNORE" -format=lcov > "$COV_OUT/lcov.info" 2>/dev/null

# Numerical core only: where a coverage gap can hide a silently-wrong answer.
# Diagnostics/dump/binaries are deliberately excluded — low coverage there is
# real but cannot corrupt a solve.
python3 - "$COV_OUT" <<'PY'
import sys, os
out = sys.argv[1]
CORE = ('pounce-algorithm','pounce-qp','pounce-convex','pounce-nlp','pounce-linsol',
        'pounce-feral','pounce-restoration','pounce-presolve','pounce-l1penalty',
        'pounce-sensitivity','pounce-sens-core','pounce-linalg','pounce-common','pounce-nl')
SKIP = ('debug.rs','iter_dump.rs','iterate_dump.rs','console.rs','output.rs')
# Examples/benches/bins are not shipped solve paths: 0% there is expected and
# would otherwise dominate the ranking and crowd out real gaps.
SKIPDIR = ('/examples/','/benches/','/bin/')
rows=[]
for l in open(os.path.join(out,'summary.txt')):
    p=l.split()
    if len(p)<10 or 'crates/' not in p[0]: continue
    try: rows.append((p[0], int(p[1]), int(p[2]), float(p[3].rstrip('%'))))
    except ValueError: pass
core=[r for r in rows
      if any(f'/{c}/' in r[0] for c in CORE)
      and not any(r[0].endswith(s) for s in SKIP)
      and not any(d in r[0] for d in SKIPDIR)]
with open(os.path.join(out,'core.txt'),'w') as f:
    if core:
        tot=sum(r[1] for r in core); mis=sum(r[2] for r in core)
        f.write(f"numerical core: {100*(1-mis/tot):.1f}% region coverage "
                f"({mis} uncovered of {tot}) across {len(core)} files\n\n")
        f.write(f"{'file':64s} {'regions':>8s} {'uncov':>7s} {'cov%':>7s}\n")
        for r in sorted(core, key=lambda r:-r[2])[:30]:
            f.write(f"{r[0].replace('crates/',''):64s} {r[1]:8d} {r[2]:7d} {r[3]:6.1f}%\n")
    else:
        f.write("no core rows parsed - check summary.txt\n")
print(open(os.path.join(out,'core.txt')).read())
PY

echo "wrote: $COV_OUT/{summary.txt,core.txt,lcov.info}"
echo
echo "NOTE: this leaves python/pounce/_pounce.abi3.so built WITH instrumentation"
echo "      (slower, and timing-sensitive tests may fail). Restore with:"
echo "      cd python && maturin develop --release"
echo "      It also stages an instrumented debug CLI at python/pounce/bin/pounce."
echo "      Remove it, or replace it with a release build, when you are done:"
echo "      rm -f python/pounce/bin/pounce"
