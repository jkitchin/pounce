# Benchmarks

The `benchmarks/` directory contains comparison harnesses that run
POUNCE against upstream Ipopt across several test suites: the Vanderbei
CUTE-in-AMPL collection, Mittelmann ampl-nlp, CHO parameter estimation,
GasLib pipelines, water-network design, electrolyte thermodynamics,
AC optimal power flow, and large-scale synthetic NLPs. Every suite is
`.nl`-driven — a directory of AMPL `.nl` files solved by both `pounce`
and `ipopt`.

Common targets:

```sh
make benchmark              # full sweep: every suite + composite report
make benchmark-report       # regenerate benchmarks/BENCHMARK_REPORT.md
make benchmark-cho          # one suite at a time
make benchmark-gas
make benchmark-water
make benchmark-mittelmann
make benchmark-vanderbei    # Vanderbei CUTE-in-AMPL collection (733 problems)
```

One suite is deliberately not `.nl`-driven:
[the warm-start benchmark](warm-start-benchmark.md) measures the cost of
solving a *sequence* of related problems, cold versus warm, across all
three of POUNCE's solve paths. Carrying a working set between solves
needs an in-process handle, so it runs through the Python API instead of
the CLI, and it reports on its own rather than into the composite
report.

The benchmark inputs themselves — the `.nl` problem files — and the
per-run logs and JSON results are regenerated locally and not tracked in
the repository. See
[`benchmarks/README.md`](https://github.com/jkitchin/pounce/blob/main/benchmarks/README.md)
for the full list and per-suite details.

## Release history

Each release's report is committed, so its numbers can be compared with
earlier releases. The table gives POUNCE's total time in seconds per
suite, summed over the problems that both POUNCE and Ipopt-MA57 solve, on
the same arm64 Mac mini with a 300 s limit per problem. From 0.15.0 on,
the Ipopt totals in these reports are identical (apart from a small change
in the LP set), so each column covers the same problems.

| Suite (total s) | [0.15][r015] | [0.16][r016] | [0.17][r017] | [0.18][r018] | [0.21][r021] | [0.23][r023] | [0.24][r024] | [0.25][r025] |
|---|---|---|---|---|---|---|---|---|
| Vanderbei | 276 | 284 | 287 | 295 | 253 | 252 | 259 | **182** |
| Mittelmann | 1063 | 1065 | 1081 | 1106 | 952 | 866 | 891 | **810** |
| large-scale | 257 | 261 | 240 | 232 | 221 | 211 | 218 | **209** |
| grid | 49 | 51 | 50 | 48 | 44 | **29** | **29** | **29** |
| QP | 94 | 103 | 97 | 105 | 59 | 54 | 54 | **52** |
| LP | 316 | 316 | 320 | 145 | 90 | **86** | 87 | 91 |
| CHO | 3.1 | 3.1 | 3.1 | 3.0 | 2.8 | 2.0 | 2.0 | **1.9** |
| Strict Optimal (of 1345) | 1309 | 1309 | 1310 | 1307 | 1309 | 1309 | 1309 | 1310 |

Water, gas and electrolyte each take under a second and have not changed
noticeably. 0.19 and 0.20 shipped without a sweep. Before 0.15 the suites
held different problems (large-scale took about 10 s, and Mittelmann ran
under a different Ipopt time limit), so those totals do not line up.

Read the table for its direction, not its exact percentages:

- each release is one run, so a few percent on any one suite is within
  noise. 0.24 is 1–3% slower than 0.23 on every suite, including those no
  0.24 change touches; run back to back on models from those suites, the
  two binaries take the same time. 0.25's 30% on Vanderbei is not noise: a few
  models dominate it (`scurly30` 24.9 to 5.8 s, `sensors` 17.4 to 9.3 s);
- releases before 0.23 did not record their thread settings; 0.23 ran
  with `RAYON_NUM_THREADS` set to the machine's 14 cores, which should
  match the earlier default but cannot be checked for them;
- a report's provenance row can name the previous version, because the
  sweep ran before the version bump; the columns here are labelled by the
  release each report was made for.

[r015]: https://github.com/jkitchin/pounce/blob/6a44b87e21892980e8e6ae6cc20f1cc0b51eeb39/benchmarks/BENCHMARK_REPORT.md
[r016]: https://github.com/jkitchin/pounce/blob/0f4625683021f5c9e7eb1ecd20042e2bd3f657f0/benchmarks/BENCHMARK_REPORT.md
[r017]: https://github.com/jkitchin/pounce/blob/fe794022740051cc5deeabe649c52e17a85320db/benchmarks/BENCHMARK_REPORT.md
[r018]: https://github.com/jkitchin/pounce/blob/2d35a6cbac444617c5f80d03fc84d866876a250c/benchmarks/BENCHMARK_REPORT.md
[r021]: https://github.com/jkitchin/pounce/blob/bb43ee06fbc2dacb1bcf1e2f6c7f2e9ee0be37bf/benchmarks/BENCHMARK_REPORT.md
[r023]: https://github.com/jkitchin/pounce/blob/6e17d711ee0d9d04c67e5216f4901bfc086ba9e8/benchmarks/BENCHMARK_REPORT.md
[r024]: https://github.com/jkitchin/pounce/blob/174adae1fa223cfbc29e2cebaa1cb37512519f81/benchmarks/BENCHMARK_REPORT.md
[r025]: https://github.com/jkitchin/pounce/blob/9b6faa5617fa75d5c5a68e827f59a5ef0b3041cc/benchmarks/BENCHMARK_REPORT.md
