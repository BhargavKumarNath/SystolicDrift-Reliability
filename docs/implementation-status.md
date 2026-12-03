# Implementation status

What is implemented, what is verified and what is not. Every result is software emulation on CPU or MPS, measured on one Apple M1 (8 GB). Nothing is validated against hardware. Version history is in [`../CHANGELOG.md`](../CHANGELOG.md).

## Versions

| Version | Scope | Status | Findings |
| --- | --- | --- | --- |
| 0.1.0 | Cycle-stepped systolic simulator, dtypes, tiling, tensor metrics, 144-run ablation | Complete | [systolic-ablation](findings/systolic-ablation.md) |
| 0.2.0 | Model-level numerical impact of one replaced projection | Complete (2026-11-28) | [projection-impact](findings/projection-impact.md) |
| 0.3.0 | Batch invariance and execution-path experiments | Complete (2026-11-28) | [batch-invariance](findings/batch-invariance.md) |
| 0.4.0 | Block-scaled formats, Hopper-inspired accumulation, accumulator mitigations | Complete (2026-11-29) | [arithmetic-formats](findings/arithmetic-formats.md) |
| 0.5.0 | Selective precision and cost/accuracy optimisation | Complete (2026-11-29) | [selective-precision](findings/selective-precision.md) |
| 1.0.0 | Performance, usability and log-prob conformance | Complete (2026-11-29) | [performance](findings/performance.md), [logprob-conformance](findings/logprob-conformance.md) |
| 1.1.0 | Offline `demo`, single-file HTML reports, bring-your-own-model guide | Complete (2026-12-02) | None. The demo uses random weights and demonstrates the method only |
| 1.1.1 | PyPI packaging, release workflow, community files, canonical results re-run from a clean tree | Prepared (2026-12-03), not yet released | None |

Canonical result directories and their git provenance are listed in [results-format.md](results-format.md#provenance-of-the-canonical-results).

## Version 1.0 acceptance criteria

| Criterion | Status | Evidence |
| --- | --- | --- |
| Rust: profile the expanded workload | PASS | `cProfile` of the v0.1, v0.2 and v0.5 workloads. Hot spots: the cycle-stepped simulator loop (3.2 s per `down_proj` call) and full-vocabulary `argsort` (331 ms per 80 positions) |
| Rust: benchmark representative cases | PASS | `scripts/benchmark_core.py` on SmolLM2 projection shapes, `results/benchmarks/core_m1.json` |
| Rust: port only expensive paths, with parity tests and measured speedup | PASS (no Rust) | Both hot spots fixed in NumPy with bitwise parity: vectorised systolic engine 70x to 86x (`tests/test_simulator_engines.py`), partition top-k 10.6x. The emulator is now 48% of a v0.5 run, so a native kernel is bounded at 1.9x by Amdahl. Rust is **deferred** on this evidence ([performance](findings/performance.md)) |
| Rust: report speedup and numerical differences | PASS | All canonical experiments re-run on v1.0 and compared at `rtol = atol = 0`: identical. End-to-end speedups 8.0x, 8.7x, 1.4x, 3.5x, 1.3x (`results/benchmarks/v1_0_reproduction.json`) |
| Python remains the research API | PASS | No public API removed. `SystolicArraySimulator(config)` defaults to the vectorised engine and `engine="cycle"` keeps the reference |
| Conformance: per-token `delta_logp` and importance ratio on identical weights and tokens | PASS | `model_metrics.token_logprobs`, `logprob_conformance`, `sequence_logprob_deltas`; `conformance.run_conformance` |
| Conformance: numerical mismatch kept distinct from stale-policy mismatch | PASS | Same checkpoint and token ids on both paths by construction; stated in the CLI help, the manifest and [methods/logprob-conformance.md](methods/logprob-conformance.md) |
| Conformance: teacher-forced, no RL framework | PASS | Teacher-forced scoring plus optional greedy continuation. No training code |
| Conformance: results | PASS | 10 valid comparisons, every path bitwise run-to-run deterministic. The FP32 path changes at most 8.7e-5 nats. The BF16 model puts 2.1% to 2.5% of tokens outside the PPO clip range |
| Packaging: CLI | PASS | `systolic-drift` and `python -m systolic_drift`, ten subcommands, `tests/test_cli.py` |
| Packaging: manifests and reproducible result directories | PASS | Every command records `invocation`. `reproduce` and `diff` reproduced every canonical result |
| Packaging: Core, Runtime and Analysis separation | PASS | `tests/test_architecture.py`: 16 modules import without torch, transformers or matplotlib |
| Packaging: CI across Python versions | PASS | `ci.yml` tests Python 3.10 and 3.13 on Ubuntu, 3.12 on macOS arm64 |
| Packaging: numerical assumptions and unsupported hardware claims documented | PASS | [architecture.md](architecture.md), method docs, findings limitations |
| CI: CLI smoke tests from the installed wheel | PASS | `ci.yml` `package` job |
| CI: benchmarks as a non-gating scheduled job | PASS | `.github/workflows/benchmarks.yml` (weekly and manual), run [47211100794](https://github.com/BhargavKumarNath/SystolicDrift-Reliability/actions/runs/47211100794) on macOS and Ubuntu |
| CI: Rust jobs | NOT APPLICABLE | No Rust core was added |
| CI: release workflow | IMPLEMENTED, not yet run | `.github/workflows/release.yml` builds, publishes to PyPI by trusted publishing and creates the GitHub Release on a `v*` tag |
| CI: conformance regression with calibrated tolerances | PASS | `numerical-regression.yml` "Execution paths" job and `scripts/ci/gates/logprob_conformance.sh`. Planted regressions fail |

## Verification

Last full local run on 2026-12-03 (M1, 8 GB, v1.1.1):

```bash
uv run ruff check . && uv run ruff format --check .
uv run pytest        # 567 passed, 3 skipped (Python 3.10 and 3.13)
```

On GitHub, `Numerical regression` last passed on `108c1dc` (nightly run 47017691179). See [ci.md](ci.md) for the jobs, gate scripts and tolerances.

## Known limitations

- **Hardware.** Accuracy results are emulation. Costs are analytical, not cycles or time. No result is a hardware measurement.
- **Scope.** One model (SmolLM2-135M), small prompt sets, batch size 1 for conformance. No sampled rollouts, padded batches or training.
- **Cross-platform numerics.** CPU and MPS differ on whole-model plans, and the GitHub runner (macOS 15) differs from the reference machine (macOS 27). CI therefore gates structure, cost, selections and flip counts exactly, and gates accuracy with ratio bounds. The batch-invariance reference for the runner is under `results/ci_reference/macos-15-arm64/`. Calibration is in [ci.md](ci.md).
- **Selective precision.** Four calibration and four held-out prompts (80 and 81 positions), so flip-rate resolution is 1.25%. Selection covers 40 designed plans per run, not the 2^210 space. The BF16 `loose` selection passes held-out by one flip.
- **Speed.** v0.5 gains only 1.3x end to end because the sequential BF16 emulator dominates. A native kernel is the deferred option.
- **Memory.** The conformance audit peaks at 2.2 to 2.7 GB RSS. Larger models need `--max-host-logit-elements` and fewer emulated candidates per run.
- **Stochastic rounding** is implemented but was not used in the v0.5 selective-precision study, because v0.4 measured it worse than round-to-nearest-even at 5 of 6 model-level targets.
- **Provenance.** The two selective-precision results record `git.dirty = true`; all other canonical results were produced from a clean tree. See [results-format.md](results-format.md#provenance-of-the-canonical-results).
