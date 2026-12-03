# Results format

Every experiment command writes one directory, `<output-root>/experiment_<UTC timestamp>_<config hash>/`. The hash identifies the configuration, so two runs of the same configuration share it.

The exception is `ablation`, which writes `ablation_summary.csv` and `ablation_details.json` directly into `--output-dir`.

## Common files

| File | Content |
| --- | --- |
| `manifest.json` | Model id and resolved revision, library versions, device, threads, deterministic flag, the full spec, prompt ids with SHA-256 hashes and token ids, seed, git state, and `spec.notes.invocation` (the command, for `reproduce`) |
| `summary.json` | Validity gates and compact findings. Model experiments hold the gates in `checks` (each `true` or `false`); conformance uses `all_valid` plus per-path `determinism`; the arithmetic study has no gates |
| `*.csv` | Metrics, one row per intervention, comparison, plan or token |
| `figures/*.png` | Plots. Skipped with `--no-figures` |
| `report.md` | Findings, validity, what was measured vs emulated, limitations, reproduction command |
| `report.html` | Only with `--html` or `systolic-drift report <dir>`: one self-contained HTML file with the disclaimer, manifest summary, recorded and reproduce commands, key tables, the rendered `report.md` and every figure embedded. No external resources |

Start with the validity gates in `summary.json`. If any is `false`, the metrics are not interpretable. Experiments also mark affected rows `skipped` (impact, selective precision) or `valid = false` (conformance) with a reason.

## Column prefixes

Four kinds of quantity are kept apart by name and never combined:

| Prefix | Quantity | Source |
| --- | --- | --- |
| `err_`, `logit_`, metric names | Numerical error | Comparison against the baseline or FP64 references |
| `sim_`, `*_cycles` | Simulated hardware cost | Idealised systolic array model |
| `cost_` | Analytical cost | `cost.matmul_cost` exact counts |
| `wall_` | Measured wall-clock time | `time.perf_counter` on the machine that ran it |

`diff` and the CI gates never compare `wall_` columns.

## Per experiment

| Experiment | Output root (scripts) | CSVs and JSON beyond the common files |
| --- | --- | --- |
| Systolic ablation | `results/` | `ablation_summary.csv` (one row per configuration and projection: error metrics, cycles, utilisation, weight loads, drains, `wall_time_sec`), `ablation_details.json` |
| Projection impact | `results/model_impact/` | `projection_metrics.csv` (one row per intervention), `layer_propagation.csv` (hidden-state deviation after each layer), `logits_metrics.json` (checks, reference top-k, per-position comparisons) |
| Arithmetic impact | `results/arithmetic_impact/` | Same as projection impact. Configuration columns are flattened (`cfg_operand_format`, `cfg_accumulator_promotion_interval`). `sim_*` holds analytical counts. `sim_total_cycles` exists only for systolic configurations |
| Arithmetic study | `results/arithmetic_study/` | `study.csv` (one row per measurement, key `row_id`) |
| Batch invariance | `results/batch_invariance/` | `contexts.csv`, `comparisons.csv`, `attribution.csv`, `attribution.json`, `kernel_probe.csv`, `logits_metrics.json` (per-position metrics for non-equal comparisons and the SHA-256 of every request's logits in every context) |
| Selective precision | `results/mitigation/` | `plans.csv` (one row per plan and prompt set), `selections.csv` (cheapest plan per family and budget, with held-out outcome), `sensitivity.csv` (single-projection profiles and ranks), `unit_metrics.csv` (per-unit local error and cost), `plans.json` (nested rows with overridden unit lists) |
| Demo (`demo`) | `./systolic-drift-results/demo/` | `demo_audit.csv`, `demo_batch.csv`, `demo_formats.csv`, `demo_mitigation.csv` (the compact tables, compared by `reproduce --diff`), and one complete result directory per section in `audit/`, `batch_audit/`, `formats/` and `mitigate/`. `manifest.json` has `"experiment": "demo"`, `model.random_weights: true` and `sections` (relative paths) |
| Log-prob conformance | `results/conformance/` | `comparisons.csv`, `sequence_metrics.csv`, `token_metrics.csv` (per token: delta, ratio, reference margin, KL, whether the token is the reference argmax) |

The CLI writes to `./systolic-drift-results/` instead of `results/`, unless `--output-root` is given.

## What is written to disk

- Raw prompt text: only with `--store-prompt-text`.
- Token ids: always, because `reproduce` needs them. They decode back to the prompts, so treat result directories like the prompts themselves.
- Not written: weights, full activations, full logits.
- Logit-level evidence takes three forms:
  - metrics;
  - top-k ids and values per position;
  - SHA-256 digests of logits (batch invariance), so another run can check bitwise agreement without the tensors.

## Comparing directories

```bash
systolic-drift diff <dir_a> <dir_b>                   # exact
systolic-drift diff <dir_a> <dir_b> --rtol 1e-6       # numeric cells within atol + rtol * |a|
systolic-drift reproduce <dir> --diff                 # re-run from the manifest, then diff
```

CI uses `scripts/ci/compare_results.py` instead, because it needs per-column tolerances and row filters. See [CONTRIBUTING.md](../CONTRIBUTING.md#continuous-integration).

## Committed results

| Path | What |
| --- | --- |
| `results/ablation_summary.csv`, `results/ablation_details.json` | Canonical systolic ablation |
| `results/model_impact/experiment_20261203T213953Z_45b63a62` | Canonical projection impact |
| `results/batch_invariance/experiment_20261203T214049Z_a8d2a918` | Canonical batch invariance, CPU |
| `results/batch_invariance/experiment_20261203T214237Z_9d0beadc` | Batch invariance, MPS (not gated in CI) |
| `results/arithmetic_impact/experiment_20261203T214409Z_5a015712` | Canonical arithmetic impact |
| `results/arithmetic_study/experiment_20261203T214414Z_202f47d1` | Canonical arithmetic study |
| `results/mitigation/experiment_20261129T081501Z_cbab3aae` | Canonical selective precision |
| `results/mitigation_mps/experiment_20261129T094344Z_d759bd13` | Selective precision on MPS, used to calibrate CI tolerances |
| `results/conformance/experiment_20261203T214834Z_dd7f7813` | Canonical log-prob conformance |
| `results/demo/experiment_20261203T214837Z_9e045183` | `systolic-drift demo --html` sample on a random-weight model. Demonstrates the method; not a finding and not gated in CI |
| `docs/samples/conformance-report.html` | The canonical conformance result rendered by `systolic-drift report` (the result directory itself is unchanged) |
| `results/benchmarks/core_m1.json` | Core kernel timings on the M1 |
| `results/benchmarks/v1_0_reproduction.json` | Zero-tolerance re-runs of every canonical result, with wall times |
| `results/ci_reference/macos-15-arm64/batch_invariance/` | Batch-invariance reference for the GitHub runner (see its `PROVENANCE.md`) |

## Provenance of the canonical results

Each manifest records `git.commit` and `git.dirty` at run time.

On 2026-12-03 every canonical experiment except selective precision was re-run from a clean checkout of `main` at `108c1dc` and compared with the result it replaced using `systolic-drift diff` at `rtol = atol = 0`. All were identical, including the summaries, attribution and logit digests, so the new directories replaced the old ones. The old directories remain in git history at `108c1dc`.

| Result | Recorded `git.commit` | Recorded `dirty` | Replaced (identical) |
| --- | --- | --- | --- |
| `model_impact/experiment_20261203T213953Z_45b63a62` | `108c1dc` | false | `20261128T150446Z_cd7dfd45` |
| `batch_invariance/experiment_20261203T214049Z_a8d2a918` | `108c1dc` | false | `20261128T234128Z_0e3dd5d7` |
| `batch_invariance/experiment_20261203T214237Z_9d0beadc` | `108c1dc` | false | `20261128T234653Z_8c001952` |
| `arithmetic_impact/experiment_20261203T214409Z_5a015712` | `108c1dc` | false | `20261129T004835Z_27af3df5` |
| `arithmetic_study/experiment_20261203T214414Z_202f47d1` | `108c1dc` | false | `20261129T002720Z_202f47d1` |
| `conformance/experiment_20261203T214834Z_dd7f7813` | `108c1dc` | false | `20261129T111645Z_fe110df5` |
| `demo/experiment_20261203T214837Z_9e045183` | `108c1dc` | false | `20261202T150214Z_f0f02a35` |

The recorded `--output-root` of these runs is the ignored directory `systolic-drift-results/rerun/`. They were written there because uncommitted files under `results/` would have marked the later runs dirty, and were then moved to `results/` unchanged. `reproduce` ignores the recorded output root.

The systolic ablation has no manifest. Its re-run on the same day matched `ablation_summary.csv` in every non-wall-clock cell, so the committed files were kept.

The two selective-precision results were not re-run (over 30 minutes each) and still record `git.dirty = true`, because they were produced while their code was uncommitted:

| Result | Recorded `git.commit` | Recorded `dirty` | Commit that added it |
| --- | --- | --- | --- |
| `mitigation/experiment_20261129T081501Z_cbab3aae` | `1bd83e3` | true | `371e011` |
| `mitigation_mps/experiment_20261129T094344Z_d759bd13` | `1bd83e3` | true | `371e011` |

Their manifests are left as written, because editing them would falsify the record. `results/benchmarks/v1_0_reproduction.json` records that the canonical mitigation result matched a v1.0 re-run at zero tolerance. It names the result directories as they were at the time.

Manifests record `git.dirty_paths`, the uncommitted files outside `results/` (at most 50), so a dirty run says what differed from `git.commit`. `dirty_paths` is `null` when git is unavailable. Commit before a canonical run to get `dirty = false`. Uncommitted result directories also count as dirty, so write a batch of canonical runs to an ignored directory first.
