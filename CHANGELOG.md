# Changelog

Each release adds one capability, and its canonical result is committed under `results/`. Methods and findings live in [`docs/`](docs).

## Unreleased

- **Python:** requires 3.12 or newer (was 3.10). Python 3.10 reached end of life in October 2026, and current numpy, torch, transformers and matplotlib no longer support it, which made Dependabot's uv updates fail to resolve. CI tests 3.12 and 3.13 on Ubuntu and 3.12 on macOS arm64.
- **CI:** the runner-shortage retry also re-runs jobs whose only failed step is an artifact upload (for example a network timeout), since the gates have already run by then.

## 1.1.1 (2026-12-03)

Release engineering. No numerical behaviour changed.

- **Provenance:** every canonical result except selective precision was re-run from a clean tree (`git.dirty = false`), matched its predecessor at zero tolerance, and replaced it. See [docs/results-format.md](docs/results-format.md#provenance-of-the-canonical-results).
- **Release:** PyPI metadata (keywords, classifiers, project URLs, `docs/pypi.md` as the package readme) and `release.yml` (trusted publishing and a GitHub Release on `v*` tags).
- **Repository:** `CITATION.cff`, `CONTRIBUTING.md`, `SECURITY.md`, issue and pull request templates, social preview image.
- **Docs:** internal process documents folded into [CONTRIBUTING.md](CONTRIBUTING.md); the 2026-11-29 nightly failure is documented there.

## 1.1.0 (2026-12-02)

Usability: see what the tool does without downloading a model, read any result as one HTML file, and run on your own checkpoint. No existing numerical behaviour changed, and no committed result was modified.

- **`systolic-drift demo`:** builds a seeded random-weight Llama (4 layers, hidden size 128) and a byte-level tokenizer in memory, then runs an execution-path audit (KV-cache decode, BF16), batch invariance, a format ladder (BF16, FP8, MXFP8, MXFP4, NVFP4) and a `bf16-accumulation` selective-precision search, offline, in about 16 s on an M1 CPU (0.4 GB peak RSS). Writes a normal, reproducible result directory with one subdirectory per section; `reproduce --diff` re-runs it bitwise. Output, `report.md`, the manifest and the HTML report all state that the weights are random. Sample: `results/demo/experiment_20261203T214837Z_9e045183`.
- **`systolic-drift report <dir> [--out FILE]`:** renders any `audit`, `batch-audit`, `impact`, `mitigate`, `study` or `demo` result directory as one self-contained HTML file. It contains the disclaimer, manifest summary, recorded and reproduce commands, key tables and the full report, with figures embedded as base64. No CDN, fonts or scripts. Standard library only (`systolic_drift.html_report`), so it imports without torch. Sample: `docs/samples/conformance-report.html`.
- **`--html`** on `audit`, `batch-audit`, `impact`, `mitigate`, `study` and `demo` writes `report.html` next to `report.md`. Every experiment command now prints `Results:`, `Report:` and `HTML report:` lines.
- **Bring your own model:** `docs/bring-your-own-model.md` covers supported architectures, every model command on a local checkpoint and on a Hub id, custom prompt files, memory and time, and troubleshooting. Every command in it was run. `scripts/make_tiny_checkpoint.py` writes a seeded tiny Llama checkpoint with a trained byte-level BPE tokenizer; `tests/test_usability.py` runs `audit`, `batch-audit`, `impact` and `mitigate` on it.
- **README:** opens with the mission statement, a table of the five arithmetic axes (command and committed finding for each, every number checked against `results/`), and a three-command "Try it in 60 seconds".
- **Docs:** `getting-started.md` (demo first run; corrected the `audit` default output path to `./systolic-drift-results/conformance/`), `cli-reference.md` (`demo`, `report`, `--html`), `results-format.md`. Tests: 567 passed, 3 skipped.
- `.gitignore` ignores `systolic-drift-results/` and `tiny-llama/`.
- **CI:** GitHub Actions moved to Node 24 versions (`actions/checkout@v7`, `actions/cache@v6`, `actions/upload-artifact@v7`, `astral-sh/setup-uv@v10.4.1`).
- **CI:** new `retry-runner-shortage.yml` re-runs a failed run when its only failures are jobs that never got a macOS runner. Runs with a real failure are not retried.
- **CI:** fewer, larger jobs. Numerical regression runs 4 jobs by area (matmul arithmetic, projection impact, execution paths, selective precision) instead of 13 shards, so a push starts 4 macOS jobs instead of 13. The projection and format gates now also require every reference intervention (`--require-all`). CI runs 3 test legs (Python 3.10 and 3.13 on Ubuntu, 3.12 on macOS) instead of 5, with lint and the wheel checks in one job and the real-model tests in the 3.13 leg. Jobs per push: 10 instead of 23.
- **Docs:** last green regression run updated to `46743870117` on `f8e0410`.

## 1.0.1 (2026-12-01)

No numerical behaviour changed.

- **Fix:** `impact` no longer fails on models with fewer than 30 layers. Without `--layers` it uses the first, middle and last decoder layer of the loaded model (still `0,15,29` on SmolLM2-135M). Out-of-range layers are rejected with the valid range.
- **Fix:** expected failures (model or tokenizer cannot be loaded, offline Hub, unsupported model, invalid arguments or specification) print one line and exit 2 instead of a traceback. `--debug` or `SYSTOLIC_DRIFT_DEBUG=1` restores the traceback. New exceptions: `systolic_drift.errors.UsageError` (a `ValueError`) and `ModelLoadError` (an `OSError`).
- **Fix:** `configs --set` with an unknown name is now an error instead of printing nothing and exiting 0.
- **Packaging:** PEP 639 license metadata (`license = "MIT"`, `license-files`), `setuptools>=77`.
- **Docs:** test counts corrected (542 passed, 3 skipped).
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
- **Log-prob conformance** (`audit`): per-token log-prob deltas and importance ratios between execution paths. Canonical result: `results/conformance/experiment_20261203T214834Z_dd7f7813`.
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

  Canonical results: `results/arithmetic_impact/experiment_20261203T214409Z_5a015712`, `results/arithmetic_study/experiment_20261203T214414Z_202f47d1`.

## 0.3.0 (2026-11-29)

- **Batch invariance** (`batch-audit`):
  - bitwise comparison of a request across batch size, order, padding, composition and chunked prefill;
  - per-operation attribution;
  - kernel probe.

  Canonical results: `results/batch_invariance/experiment_20261203T214049Z_a8d2a918` (CPU), `..._234653Z_8c001952` (MPS).

## 0.2.0 (2026-11-28)

- **Projection precision impact** (`impact`): one projection of SmolLM2-135M replaced by an emulated result, with baseline, control and intervention runs. Canonical result: `results/model_impact/experiment_20261203T213953Z_45b63a62`.

## 0.1.0 (2026-11-27)

- **Cycle-stepped systolic array simulator:** IEEE RNE dtypes, tiling, tensor metrics, and the 144-configuration ablation. Inherited from [SystolicDrift](https://github.com/BhargavKumarNath/SystolicDrift).
