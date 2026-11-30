# Findings: performance

Canonical results:
- `results/benchmarks/core_m1.json`: kernel timings;
- `results/benchmarks/v1_0_reproduction.json`: end-to-end re-runs.

All times are measured wall-clock on one MacBook Air M1 (8 GB, macOS 27, CPU). They are not hardware latency, and the optimisations leave simulated cycles unchanged by construction.

## What was optimised

`cProfile` on the canonical experiments found two hot spots. Both were pure Python or NumPy code that could be restructured without changing results.

| Hot spot | Where | Cause | Change |
| --- | --- | --- | --- |
| Systolic simulator | Systolic ablation, projection impact (`*_ws`, `*_os`) | A Python loop over every cycle of every tile: 3.2 s per `down_proj` call (20 x 1536 x 576) | The `vectorized` engine, now the default. It applies the same per-element rounding sequence with whole-array NumPy ops ([architecture.md](../architecture.md#systolic-simulator)) |
| Top-k selection | Every logit comparison | Full stable `argsort` of 49,152 logits per position | `np.argpartition` candidates plus a stable sort of those candidates. It returns exactly the indices of the full stable sort, including ties, signed zeros and infinities. NaN rows fall back to the full sort |

The cycle engine stays as the reference that the vectorised engine is tested against.

## Kernel level

`scripts/benchmark_core.py --repeats 5`, median ms, 16 x 16 array, BF16 operands and accumulator:

| Kernel | Shape (M x K x N) | Cycle engine | Vectorised | Speedup |
| --- | --- | ---: | ---: | ---: |
| Systolic WS | 20 x 576 x 576 | 1205.6 | 14.0 | 86x |
| Systolic OS | 20 x 576 x 576 | 1366.8 | 19.4 | 71x |
| Systolic WS | 20 x 1536 x 576 | 3191.5 | 40.9 | 78x |
| Systolic OS | 20 x 1536 x 576 | 3667.7 | 52.7 | 70x |
| Top-5 of 80 x 49,152 logits | | 331.9 (full argsort) | 31.3 | 10.6x |

The benchmark checks bitwise parity for every systolic case before it reports a time.

## Experiment level

Every canonical experiment was re-run through `systolic-drift reproduce <dir> --diff -- --no-figures` (the ablation through `ablation`). Each was compared with the committed CSVs at zero tolerance, with wall-clock columns excluded.

| Experiment | Rows compared | Result | Original | Current | Speedup |
| --- | --- | --- | ---: | ---: | ---: |
| Systolic ablation (144 configurations) | 144 x 37 columns | identical | 29.3 s | 3.7 s | 8.0x |
| Projection impact (60 interventions) | all CSVs | identical | 330.0 s | 38.0 s | 8.7x |
| Batch invariance (114 contexts) | all CSVs | identical | 72.2 s | 50.0 s | 1.4x |
| Arithmetic impact (108 interventions) | all CSVs | identical | 259.4 s | 74.8 s | 3.5x |
| Selective precision (3 families, 210 projections, 64 plan evaluations) | 64 + 9 + 840 + 8,400 rows | identical | 2543.3 s | 1933.2 s | 1.3x |

Original times come from each manifest's `measured_experiment_wall_time_s`. Both columns were measured on the same machine on different days, so small differences are noise.

Two experiments gain only from the top-k change:
- batch invariance, which has no systolic emulation;
- selective precision, which uses the sequential and block-scaled emulators.

## Native code: deferred

After both fixes, a reduced selective-precision run (BF16 family, layers 0 and 29) spends 19.2 s of 40.2 s (48%) in the NumPy emulator, almost all of it in the BF16 rounding loops of `sequential_matmul`. By Amdahl's law:
- an infinitely fast native kernel would give at most 1.9x on that run;
- a realistic 5x kernel would give about 1.6x.

An in-place NumPy rewrite of `round_to_bf16` measured 10.6 vs 11.9 µs per call, within noise.

A Rust extension would add a second toolchain, a build step on every platform, and a second implementation to keep bitwise equal, all for under 2x. It is deferred. These numbers are the baseline to revisit if experiments grow, for example to larger models with many emulated projections.

![Measured speedups with identical results](../../figures/v10_performance.png)

## Limits

Speedups are wall-clock on one machine, and vary with load, thermal state and BLAS. The weekly `benchmarks.yml` job records the same kernels on the GitHub runners, but does not gate on their timings.
