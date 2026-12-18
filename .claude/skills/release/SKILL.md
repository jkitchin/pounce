---
name: release
description: How to cut a POUNCE release - the three registry surfaces (PyPI pounce-solver, PyPI pyomo-pounce, 22 crates.io crates), their tag prefixes and version files, the pre-tag consistency guard, the container-image surface, creating the GitHub Release by hand, and how to check what is actually published. Use when tagging, releasing, publishing, or auditing published versions.
---

# Releasing POUNCE

pounce ships to **three** registries on each release, all three automated by
GitHub Actions (each on its own tag prefix). The crates.io publish used to be
manual; it is now automated by `release-crates.yml` (tag-triggered).

## Surfaces (all must reach the same X.Y.Z)

A pre-tag guard, `scripts/check-release-consistency.sh` (run in CI on every
PR), fails the build unless all three versions below agree **and** the
crates.io publish list matches the workspace's publishable crates in
topological order. Run it before tagging. It also checks that the C header's
`POUNCE_VERSION*` defines (`crates/pounce-cinterface/include/pounce.h`) equal
the workspace version: bump them with `Cargo.toml`.

1. **PyPI `pounce-solver`** — `.github/workflows/release-pounce.yml`, triggered
   by pushing a `python-vX.Y.Z` tag. Builds wheels (incl. Windows) + sdist,
   publishes to PyPI. Version: `python/pyproject.toml`.
2. **PyPI `pyomo-pounce`** — `.github/workflows/release-pyomo-pounce.yml`,
   triggered by a `pyomo-pounce-vX.Y.Z` tag. Version: `pyomo-pounce/pyproject.toml`.
3. **crates.io — 22 workspace crates** — automated by
   `.github/workflows/release-crates.yml`, triggered by a `vX.Y.Z` tag push
   (or run manually via `workflow_dispatch`, which defaults to a dry run). It
   runs `scripts/publish-crates.sh`, which publishes in topological order and
   is idempotent (skips any crate already live at the target version), so a
   re-run or resumed run is safe; resume a mid-batch failure with
   `--start-from <crate>`. New-crate rate limits apply on first publish only.
   Crates with `publish = false` (pounce-py, pounce-studio-pyo3, iter-diff)
   are intentionally excluded. Full procedure: `dev-notes/cargo-release.md`.
   Version: root `Cargo.toml` `[workspace.package]` (all crates inherit it via
   `version.workspace = true`), **and** the `POUNCE_VERSION`,
   `POUNCE_VERSION_MAJOR`/`_MINOR`/`_PATCH` defines in
   `crates/pounce-cinterface/include/pounce.h` — the guard fails the release
   if they lag.

   The CLI binary is also bundled inside the PyPI wheels, so an end user
   `pip install pounce-solver` does not require the crates.io publish — but the
   crates.io publish is still part of a complete release.

## Container images build for stable releases only

A fourth surface, `ghcr.io/jkitchin/pounce`, is **not** covered by the
version guard above and ships **only on a `v*` tag** (gh#599).
`.github/workflows/release-docker.yml` has no `main` trigger: the
source-built image no longer goes out as `:edge` / `:sha-<short>` on every
merge, so those tags sit frozen at whatever commit last published them and
must not be read as "tip of `main`". `make docker` is how you get an image
of an unreleased fix; a manual workflow run (`variant=source`,
`dry_run=false`) publishes one if a bug report needs it.

Every publishing workflow — the three registry releases, this one, and the
docs deploy — gates its first job on `github.repository ==
'jkitchin/pounce'`. Forks receive tags when they sync, and none of these can
succeed there, so without the gate a contributor's fork sync is a failed run
and an email. Keep the gate on the job every other job reaches through
`needs`; `pull_request` runs in the base repo's context, so PR checks are
unaffected. `coverage.yml` carries the same gate for the same reason — it is
not a publishing workflow, but it needs `secrets.CODECOV_TOKEN`, which no fork
has, and it fails loudly on a bad upload.

## GitHub Release

Created **by hand** (`gh release create vX.Y.Z --notes-file <file>`); no workflow
makes it. A git tag alone does NOT create a Release, and creating a Release
does NOT trigger any workflow (nothing has an `on: release` trigger).

### The Release body is a guide to the CHANGELOG, not a copy of it

The body is written for a user deciding whether and how to upgrade. It is
**never** the `## [X.Y.Z]` section of CHANGELOG.md pasted in. CHANGELOG.md
is the full record (measurements, internals, investigation detail); the
Release body points to it. v0.14.0 through v0.18.0 were written this way;
v0.19.0 through v0.21.0 pasted the CHANGELOG section (v0.21.0: 1404 lines,
82 entries) and drew gh#1383. Follow the structure of
<https://github.com/jkitchin/pounce/releases/tag/v0.18.0>, but not its
references: it writes `gh#NNNN` (27 times), its CHANGELOG anchor is dead
(tag date, not the heading's date) and its counts do not come out of the
commands below. The rewritten
<https://github.com/jkitchin/pounce/releases/tag/v0.21.0> is the first body
written under this rule and gets all three right:

1. **One line of counts:** `POUNCE X.Y.Z: N commits and M merged pull
   requests since A.B.C.` Commits: `git rev-list --no-merges --count
   vA.B.C..vX.Y.Z`; merged PRs: `git log --merges --oneline vA.B.C..vX.Y.Z |
   grep -c "Merge pull request"`. A cloud session's clone is shallow and
   undercounts silently: `git fetch --deepen=2000 origin` first, then check
   that `git rev-list --count vA.B.C..vX.Y.Z` (merges **included**) equals
   `gh api repos/jkitchin/pounce/compare/vA.B.C...vX.Y.Z --jq
   .total_commits`, which also counts merges. Only once they agree, report
   the `--no-merges` number. (v0.20.0..v0.21.0, merges included, read 307
   in a shallow clone against 372 from the API; `--no-merges` on the full
   history is 268.)
2. **One paragraph** saying what the release is about, in plain language.
3. **A link to the full entry:** `The full entry for every change is in
   [CHANGELOG.md](https://github.com/jkitchin/pounce/blob/vX.Y.Z/CHANGELOG.md#xyz---yyyy-mm-dd).
   This is a guide to it.` The anchor's date is the one in the CHANGELOG
   heading (`## [X.Y.Z] - YYYY-MM-DD`), which can differ from the tag date:
   v0.18.0's heading says 2026-11-22, and its Release linked `-2026-11-21`.
4. **`## If you upgrade only for one thing`**: the one or two changes most
   users should know about.
5. **Sections by theme** (an engine, a frontend, solve quality, extending
   and embedding), not by Keep-a-Changelog type. Fold related
   CHANGELOG entries into one bullet; drop internal-only ones (test
   harnesses, refactors, CI) unless a user would notice.
6. **`## Benchmarks`**, in every body, including a release with no
   sweep. A user comparing POUNCE with other solvers looks for it here
   (gh#1383). v0.19.0 through v0.21.0 shipped without one until it was
   added by hand. Give:
   - the host, the time limit and the commit swept;
   - strict-Optimal counts for POUNCE and Ipopt-MA57, with the previous
     release's for comparison;
   - every model whose status or objective moved;
   - MacMPEC.

   End with `Full report:
   [benchmarks/BENCHMARK_REPORT.md](https://github.com/jkitchin/pounce/blob/<ref>/benchmarks/BENCHMARK_REPORT.md).`

   `<ref>` is `vX.Y.Z` only if the report was committed before the tag.
   Check: `git log -1 --format='%h %s' vX.Y.Z --
   benchmarks/BENCHMARK_REPORT.md` must name this release's sweep. The
   0.21.0 sweep merged after its tag (#1379), so `blob/v0.21.0/` shows
   0.18.0's report; that Release links the merge commit's full SHA instead.
   If no sweep was run, say so and link the most recent report, as v0.19.0
   and v0.20.0 do.
7. **`## Known issues`**: regressions and limitations, and **breaking
   changes** (Rust API struct fields and enum variants, changed defaults,
   removed options) gathered in one place.
8. **`## Install`**: the pip / cargo / docker block with the version.

Size and style:

- Each bullet one to three sentences: what changed for the user, and a
  number when it is the point. The mechanism and the investigation stay in
  CHANGELOG.md.
- Aim for roughly 100 to 150 lines and under about 15k characters. A
  release with more changes gets more aggressive folding, not a longer
  body. If the draft is past 200 lines, cut.
- Write issue and PR references as `#1234` (or `owner/repo#1234` for
  another repository) so GitHub links them. `gh#1234` is the CHANGELOG's
  convention and renders as dead text on a Release page.
- Check the body against the CHANGELOG section before publishing: every
  user-visible change is either in it or deliberately left to the link, and
  every number in it matches the CHANGELOG.

Attach the Claude Desktop extension: `make mcpb` writes
`dist/pounce-studio-<v>.mcpb`, stamped with `python/pyproject.toml`'s version
and pinning `pounce-solver[mcp]==<v>`, so build it from the release commit and
upload it **after** the PyPI release is live (`gh release upload vX.Y.Z
dist/pounce-studio-*.mcpb`) — before then the pin does not resolve and the
extension fails to install. The first release that contains `pounce.studio`
is the first one the extension (and the `[mcp]` extra) works with.

## Checking what's published (don't get this wrong)

crates.io API needs a User-Agent or it silently looks unpublished:

    curl -s -H "User-Agent: pounce-release-check (jkitchin@andrew.cmu.edu)" \
      https://crates.io/api/v1/crates/<name> | python3 -c \
      "import sys,json; c=json.load(sys.stdin).get('crate'); print(c['max_version'] if c else 'NOT PUBLISHED')"

Sanity-check against `serde` first; if serde reads NOT PUBLISHED your request is
being rejected, not the crate missing.
