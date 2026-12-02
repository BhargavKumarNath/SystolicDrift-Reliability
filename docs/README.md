# SystolicDrift documentation

SystolicDrift measures how arithmetic choices (operand format, accumulator precision, reduction order, batch shape, execution path) change the numerics of LLM inference. All arithmetic is software emulation on CPU or MPS. No result is a hardware measurement.

Docs are split into three groups:
- **reference docs**, which describe the tool as it is now;
- **methods**, which define each experiment;
- **findings**, which record measured results against a committed result directory.

## Reference

| Doc | Covers | Read it when |
| --- | --- | --- |
| [getting-started.md](getting-started.md) | Install, first offline run, first model run, time and memory per experiment | You are setting up the project |
| [bring-your-own-model.md](bring-your-own-model.md) | Supported architectures, every model command on a local checkpoint or Hub id, custom prompts, memory and time, troubleshooting | You want to run on your own model |
| [cli-reference.md](cli-reference.md) | Every `systolic-drift` subcommand, its options, defaults and exit codes | You are running experiments |
| [python-api.md](python-api.md) | Importable entry points with runnable examples | You are scripting experiments or embedding the Core |
| [architecture.md](architecture.md) | Module layers, data flow, simulator and emulator design, intervention contract, what is not implemented | You are changing the code |
| [results-format.md](results-format.md) | Result directory layout, `manifest.json`, CSV schemas, what is written to disk | You are reading or comparing results |
| [ci.md](ci.md) | The four workflows, regression jobs, gate scripts, tolerances, recalibrating a reference | A CI job failed, or you are adding one |
| [development.md](development.md) | Tests, lint, adding a capability, regenerating figures and canonical results | You are contributing |
| [implementation-status.md](implementation-status.md) | Per-version status, v1.0 acceptance criteria, verification, known limitations | You want to know what is done and what is not |

## Methods

One doc per experiment, covering:
- the question;
- the procedure and controls;
- the metrics;
- how to run it;
- its limits.

| Capability | Method | CLI command |
| --- | --- | --- |
| Systolic array ablation | [methods/systolic-ablation.md](methods/systolic-ablation.md) | `ablation`, `simulate` |
| Projection precision impact | [methods/projection-impact.md](methods/projection-impact.md) | `impact` |
| Batch invariance | [methods/batch-invariance.md](methods/batch-invariance.md) | `batch-audit` |
| Arithmetic formats and accumulators | [methods/arithmetic-formats.md](methods/arithmetic-formats.md) | `impact --config-set`, `study` |
| Selective precision | [methods/selective-precision.md](methods/selective-precision.md) | `mitigate` |
| Log-prob conformance | [methods/logprob-conformance.md](methods/logprob-conformance.md) | `audit` |

## Findings

Each findings doc reports one canonical run of SmolLM2-135M, made on an Apple M1 (8 GB). Every number in it comes from the result directory it names under `results/`.

| Findings | Canonical result |
| --- | --- |
| [findings/systolic-ablation.md](findings/systolic-ablation.md) | `results/ablation_summary.csv` |
| [findings/projection-impact.md](findings/projection-impact.md) | `results/model_impact/experiment_20261128T150446Z_cd7dfd45` |
| [findings/batch-invariance.md](findings/batch-invariance.md) | `results/batch_invariance/experiment_20261128T234128Z_0e3dd5d7` (CPU), `..._234653Z_8c001952` (MPS) |
| [findings/arithmetic-formats.md](findings/arithmetic-formats.md) | `results/arithmetic_impact/experiment_20261129T004835Z_27af3df5`, `results/arithmetic_study/experiment_20261129T002720Z_202f47d1` |
| [findings/selective-precision.md](findings/selective-precision.md) | `results/mitigation/experiment_20261129T081501Z_cbab3aae` |
| [findings/logprob-conformance.md](findings/logprob-conformance.md) | `results/conformance/experiment_20261129T111645Z_fe110df5` |
| [findings/performance.md](findings/performance.md) | `results/benchmarks/core_m1.json`, `results/benchmarks/v1_0_reproduction.json` |

## Samples

| Sample | What it is |
| --- | --- |
| [samples/conformance-report.html](samples/conformance-report.html) | The canonical conformance result rendered by `systolic-drift report` as one self-contained HTML file |
| [`../results/demo/`](../results/demo/) | A committed `systolic-drift demo --html` result (random-weight model; demonstrates the method, not a finding) |

Version history is in [`../CHANGELOG.md`](../CHANGELOG.md).
