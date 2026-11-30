# Changelog

Each release adds one capability, and its canonical result is committed under `results/`. Methods and findings live in [`docs/`](docs/README.md).

## Unreleased

- Docs restructured into reference, methods and findings (`docs/README.md`). `docs/` is now tracked.
- Added `docs/implementation-status.md` (per-version status, v1.0 acceptance criteria, known limitations).
- Manifests now record `git.dirty_paths` beside `git.commit` and `git.dirty`. Provenance of the committed canonical results is tabulated in `docs/results-format.md`.

## 1.0.0 (2026-11-29)

- **Packaging and CLI:**
  - `systolic-drift` CLI with ten subcommands;
  - prompt sets packaged in the wheel;
  - `reproduce` re-runs an experiment from its manifest, and `diff` compares result directories.
- **Performance:**
  - vectorised systolic engine, 70x to 86x per matmul and bitwise identical to the cycle engine;
  - partition-based top-k, 10.6x;
  - every canonical result re-run and matched at zero tolerance;
  - native code deferred on profiling evidence.
- **Log-prob conformance** (`audit`): per-token log-prob deltas and importance ratios between execution paths. Canonical result: `results/conformance/experiment_20261129T111645Z_fe110df5`.
- **CI:**
  - jobs named by capability;
  - a shared setup action;
  - a 13-shard regression matrix with gate scripts;
  - single **CI gate** and **Regression gate** checks.
- **Fix:** `reproduce <dir> -- <overrides>` on Python 3.10 and 3.11. Before 3.12, argparse does not pass option-like tokens after `--` to the trailing argument.

## 0.5.0 (2026-11-29)

- **Selective precision** (`mitigate`):
  - execution plans over every decoder projection;
  - an analytical cost model;
  - Pareto frontiers;
  - error budgets declared before the run;
  - held-out validation.

  Canonical result: `results/mitigation/experiment_20261129T081501Z_cbab3aae`.

## 0.4.0 (2026-11-29)

- **Arithmetic formats and accumulators:**
  - OCP MX (MXFP4, MXFP8) and NVFP4 operand formats;
  - a paper-derived Hopper-inspired FP8 accumulator;
  - Kahan, stochastic rounding and chunked reduction.

  Canonical results: `results/arithmetic_impact/experiment_20261129T004835Z_27af3df5`, `results/arithmetic_study/experiment_20261129T002720Z_202f47d1`.

## 0.3.0 (2026-11-29)

- **Batch invariance** (`batch-audit`):
  - bitwise comparison of a request across batch size, order, padding, composition and chunked prefill;
  - per-operation attribution;
  - kernel probe.

  Canonical results: `results/batch_invariance/experiment_20261128T234128Z_0e3dd5d7` (CPU), `..._234653Z_8c001952` (MPS).

## 0.2.0 (2026-11-28)

- **Projection precision impact** (`impact`): one projection of SmolLM2-135M replaced by an emulated result, with baseline, control and intervention runs. Canonical result: `results/model_impact/experiment_20261128T150446Z_cd7dfd45`.

## 0.1.0 (2026-11-27)

- **Cycle-stepped systolic array simulator:** IEEE RNE dtypes, tiling, tensor metrics, and the 144-configuration ablation. Inherited from [SystolicDrift](https://github.com/BhargavKumarNath/SystolicDrift).
