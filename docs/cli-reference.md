# CLI reference

`systolic-drift <command> [options]`. `systolic-drift <command> --help` prints the same options. `systolic-drift --version` prints the package version.

| Command | Purpose | Loads a model | Method |
| --- | --- | --- | --- |
| [`demo`](#demo) | Audit, batch-audit, a format ladder and mitigate on a random-weight model, in one offline run | no (builds a random model in memory) | all of the below |
| [`simulate`](#simulate) | One matmul on the simulated systolic array | no | [systolic-ablation](methods/systolic-ablation.md) |
| [`ablation`](#ablation) | 144-configuration systolic grid on two SmolLM2 projections | optional | [systolic-ablation](methods/systolic-ablation.md) |
| [`impact`](#impact) | Replace one projection with an emulated result, measure the logits | yes | [projection-impact](methods/projection-impact.md), [arithmetic-formats](methods/arithmetic-formats.md) |
| [`batch-audit`](#batch-audit) | One request alone vs in other batch, padding and prefill contexts | yes | [batch-invariance](methods/batch-invariance.md) |
| [`study`](#study) | Seeded matmul study of block-scaled formats and accumulators | no | [arithmetic-formats](methods/arithmetic-formats.md) |
| [`mitigate`](#mitigate) | Selective-precision plans over every projection, cheapest plan per error budget | yes | [selective-precision](methods/selective-precision.md) |
| [`audit`](#audit) | Per-token log-prob conformance of candidate execution paths | yes | [logprob-conformance](methods/logprob-conformance.md) |
| [`report`](#report) | Render a result directory as one self-contained HTML file | no | |
| [`configs`](#configs) | List configuration sets, emulation labels, devices, dtypes, projections | no | |
| [`reproduce`](#reproduce) | Re-run an experiment from its `manifest.json` | as recorded | |
| [`diff`](#diff) | Compare the CSVs of two result directories | no | |

## Exit codes

| Code | Meaning |
| --- | --- |
| 0 | Success. For `diff` and `reproduce --diff`, results are identical within tolerance |
| 1 | `demo`: a section failed its validity checks. `audit`: at least one comparison is invalid (a path was not run-to-run deterministic). `mitigate`: plans were skipped. `diff`, `reproduce --diff`: results differ. Also any unexpected error, which prints its traceback |
| 2 | Expected failure: invalid arguments, unreadable input, a configuration or run limit that is rejected, a model or tokenizer that cannot be loaded, or an unsupported model |

Expected failures print one `error: ...` line to stderr. `--debug` (before or after the command), or `SYSTOLIC_DRIFT_DEBUG=1`, shows the full traceback instead. `--debug` is not recorded in manifests.

## Shared options

Model commands (`impact`, `batch-audit`, `mitigate`, `audit`):

| Option | Default | Notes |
| --- | --- | --- |
| `--model-id`, `--model` | `HuggingFaceTB/SmolLM2-135M` | Hub id or local checkpoint directory. Llama family only, otherwise `UnsupportedModelError` |
| `--revision` | none (Hub `main`) | Branch, tag or commit. The resolved commit is recorded in the manifest |
| `--device` | `cpu` | `cpu` or `mps`. Not on `audit`, where the device is part of each path |
| `--dtype` | `float32` | `float32`, `bfloat16`, `float16`. Only `float32` is validated for emulated projections |
| `--seed` | 0 | Seeds torch |
| `--no-deterministic-algorithms` | off | Skips `torch.use_deterministic_algorithms(True)` |
| `--store-prompt-text` | off | Writes raw prompt text into `manifest.json` |
| `--no-figures` | off | Skips `figures/*.png` |
| `--output-root` | `./systolic-drift-results/<experiment>` | Parent of the `experiment_<UTC time>_<hash>/` directory. `<experiment>` is `model_impact`, `batch_invariance`, `mitigation` or `conformance` |
| `--html` | off | Also write `report.html` into the result directory (see [`report`](#report)). Also on `study` and `demo` |

Every experiment command prints `Results:` (the directory), `Report:` (its `report.md`) and `HTML report:` (the `report.html` path with `--html`, otherwise the `systolic-drift report` command to make one).

The scripts `scripts/run_model_impact.py`, `run_batch_invariance.py`, `run_mitigation.py`, `run_arithmetic_study.py` and `run_experiments.py` call the same code with the same options. They default `--output-root` to `results/<experiment>/` in the repository.

## demo

Builds a seeded random-weight Llama in memory (4 decoder layers, hidden size 128, MLP 256, 4 heads with 2 KV heads, byte-level tokenizer with 258 tokens) and runs, with the same code as the full commands:

1. an execution-path audit: KV-cache decode, BF16, and BF16 decode vs the CPU FP32 full forward, 8 prompts plus 8 greedy tokens each;
2. batch invariance with the default `batch-audit` contexts (batch size, order, padding, composition, chunked prefill);
3. a format ladder: the middle layer's `down_proj` replaced by BF16, FP8 E4M3 (per-tensor scale), MXFP8, MXFP4 and NVFP4 operands with FP64 accumulation;
4. a selective-precision search: the `bf16-accumulation` family over all 28 projections under the default budgets, with held-out validation.

Nothing is downloaded. It takes about 16 s and 0.4 GB peak RSS on an M1 CPU. The weights are random, so the numbers demonstrate the method and are not findings about real LLMs. This is stated in the terminal output, `report.md`, `manifest.json` and the HTML report.

| Option | Default | Notes |
| --- | --- | --- |
| `--seed` | 0 | Seeds the random weights and torch. The same seed gives bitwise-identical results |
| `--no-figures` | off | |
| `--output-root` | `./systolic-drift-results/demo` | |
| `--html` | off | Also write `report.html` |

The result directory holds `manifest.json` (with `"experiment": "demo"`, `model.random_weights: true` and `sections`), `summary.json`, `report.md`, `demo_audit.csv`, `demo_batch.csv`, `demo_formats.csv`, `demo_mitigation.csv`, and one complete result directory per section under `audit/`, `batch_audit/`, `formats/` and `mitigate/`. `systolic-drift reproduce <dir> --diff` re-runs it and compares the four `demo_*.csv` files.

```bash
systolic-drift demo --html
systolic-drift demo --seed 1 --no-figures --output-root out
```

## simulate

Runs `C = A @ B` on the simulated PE grid. Operands are seeded Gaussian matrices, or `.npy` files.

| Option | Default | Values |
| --- | --- | --- |
| `--m`, `--k`, `--n` | 16, 256, 256 | Synthetic operand shape |
| `--a`, `--b` | none | `.npy` files, shapes `(M, K)` and `(K, N)` |
| `--seed` | 0 | |
| `--input-dtype` | `bf16` | `fp64`, `fp32`, `fp16`, `bf16`, `fp8_e4m3`, `fp8_e5m2` |
| `--acc-dtype` | `fp32` | `fp64`, `fp32`, `fp16`, `bf16` |
| `--dataflow` | `weight_stationary` | `weight_stationary`, `output_stationary` |
| `--loop-order` | `M-N-K` | `M-N-K`, `K-M-N`, `K-N-M` |
| `--array-size` | `16x16` | `ROWSxCOLS` |
| `--tile-m`, `--tile-k`, `--tile-n` | array size | Custom tile shape |
| `--fma` | off | Fused multiply-add (one rounding per MAC) |
| `--engine` | `vectorized` | `vectorized`, `cycle` (bitwise identical; `cycle` is the reference) |
| `--json` | off | Print JSON |
| `--output` | none | Also write the JSON to this path |

```bash
systolic-drift simulate --a act.npy --b weight_t.npy --acc-dtype bf16 --json
```

## ablation

The full grid is 2 array sizes x 2 dataflows x 3 loop orders x 2 input dtypes x 3 accumulator dtypes x 2 projections, 144 runs. Inputs are quantised once per input dtype.

| Option | Default | Notes |
| --- | --- | --- |
| `--source` | `auto` | `huggingface`, `synthetic`, or `auto` (tries Hugging Face, falls back to synthetic) |
| `--model-id` | SmolLM2-135M | |
| `--seq-len` | 16 | M dimension |
| `--max-k`, `--max-n` | 256, 256 | Slice of the projection; 0 keeps the full dimension |
| `--seed` | 42 | Synthetic workloads only |
| `--output-dir` | `./systolic-drift-results/ablation` (`results/` via `scripts/run_experiments.py`) | Writes `ablation_summary.csv` and `ablation_details.json` |

## impact

Each run replaces one projection with an emulated result (baseline, control, then intervention) and measures the effect on the final logits.

| Option | Default | Notes |
| --- | --- | --- |
| `--prompts` | packaged `smoke_v0_2.jsonl` | |
| `--max-seq-len` | 32 | |
| `--layers` | first, middle and last layer | `0,15,29` on SmolLM2-135M. Out-of-range values are rejected after the model loads, and the message names the valid range |
| `--projections` | `q_proj,v_proj,o_proj,down_proj` | Any of `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| `--config-set` | `v0.2` | `v0.2`, `v0.4-accumulation`, `v0.4-formats`, `v0.4-mitigation`, `v0.4` (union, 18), `v0.5-weight-formats` |
| `--configs` | all in the set | Comma-separated labels from `systolic-drift configs` |
| `--top-k` | 5 | Top-k overlap metric |
| `--control-atol` | 0.0 | Control must match the baseline within this (0 = bitwise) |
| `--max-interventions` | 64 | Fails before running if layers x projections x configs exceeds it |

```bash
systolic-drift impact --layers 29 --projections down_proj \
    --configs bf16in_bf16acc_ws,bf16in_bf16acc_os_seq
systolic-drift impact --config-set v0.4 --projections q_proj,down_proj --max-interventions 108
```

## batch-audit

Each request is compared with itself executed alone, after a run-to-run determinism gate.

| Option | Default | Notes |
| --- | --- | --- |
| `--threads` | torch default | `torch.set_num_threads` |
| `--prompts` | packaged `batch_v0_3.jsonl` | |
| `--max-seq-len` | 32 | |
| `--batch-sizes` | `2,4,8` | Equal-length batches, no padding |
| `--order-batch-size` | 4 | Batch whose slot order is reversed |
| `--pad-extra` | `1,16` | Padding tokens added |
| `--padding-sides` | `right,left` | |
| `--composition-batch-size` | 4 | |
| `--composition-sets` | 3 | Neighbour sets per target |
| `--prefill-chunks` | `1,4,16` | KV-cache prefill chunk sizes |
| `--equal-len` | shortest prompt | Truncation length for batch-size contexts |
| `--repeats` | 3 | Runs per context for the determinism gate |
| `--top-k` | 5 | |
| `--no-attribution` | off | Skip per-operation tracing |
| `--max-attributions` | 400 | |
| `--max-batch-tokens` | 1024 | Batch size x padded length per forward |
| `--pad-token-id` | tokenizer pad, else EOS, else 0 | |

## study

| Option | Default |
| --- | --- |
| `--seed` | 0 |
| `--output-root` | `./systolic-drift-results/arithmetic_study` |
| `--no-figures` | off |
| `--html` | off |

## mitigate

Every plan replaces every projection in scope in the same forward pass.

| Option | Default | Notes |
| --- | --- | --- |
| `--prompts` | packaged `smoke_v0_2.jsonl` | Calibration prompts; plans are selected on these |
| `--holdout-prompts` | packaged `batch_v0_3.jsonl` | Prompts sharing an id or text with calibration are dropped |
| `--no-holdout` | off | |
| `--max-seq-len` | 32 | |
| `--families` | all | `bf16-accumulation`, `fp8-promotion`, `weight-format` |
| `--layers`, `--projections` | every decoder projection | Restricting either labels the run `PARTIAL coverage` |
| `--budget` | `loose:0.01:0.05`, `moderate:0.001:0.025`, `strict:0.0001:0` | `LABEL:MAX_KL_MEAN:MAX_FLIP_RATE`, repeatable, replaces the defaults |
| `--no-floor` | off | Skip the FP32/FP64 noise-floor plan |
| `--top-k` | 5 | |
| `--max-plans` | 96 | |

```bash
systolic-drift mitigate --families bf16-accumulation --layers 0,29   # partial scope, fast
systolic-drift mitigate --budget tight:1e-5:0 --budget relaxed:5e-2:0.1
```

## audit

A path is a comma-separated list of `key=value` pairs:

| Key | Values | Default |
| --- | --- | --- |
| `device` | `cpu`, `mps` | `cpu` |
| `dtype` | `float32`, `bfloat16`, `float16` | `float32` |
| `prefill` | `full` (one forward, no KV cache), or `N` (KV-cache prefill in chunks of N; `1` is token-by-token decode) | `full` |
| `emulate` | A label from `systolic-drift configs`, applied to every decoder projection. Needs `prefill=full` and `float32` | none |

A candidate can carry a label: `bf16_decode:dtype=bfloat16,prefill=1`.

| Option | Default | Notes |
| --- | --- | --- |
| `--prompts` | packaged `batch_v0_3.jsonl` | |
| `--max-seq-len` | 32 | |
| `--reference` | `device=cpu,dtype=float32,prefill=full` | |
| `--candidate` | required | Repeatable |
| `--generate-tokens` | 0 | Greedy tokens appended per prompt, generated on the reference path |
| `--top-k` | 5 | |
| `--ratio-threshold` | `0.001`, `0.01`, `0.2` | Repeatable; reports the fraction of tokens with `abs(ratio - 1) > EPS` |
| `--no-repeat-check` | off | Skips the second execution per path. Determinism is then unchecked and every comparison is reported valid |
| `--max-host-logit-elements` | 64,000,000 | Fails before a run that would exceed it |
| `--threads` | torch default | |

```bash
systolic-drift audit --model ./my-llama-checkpoint --prompts ./prompts.jsonl \
    --generate-tokens 16 \
    --candidate decode:prefill=1 --candidate mps:device=mps \
    --candidate bf16acc:emulate=bf16_bf16acc_chunk16_rne
```

## report

```bash
systolic-drift report <result-dir> [--out FILE]
```

Renders a result directory written by `audit`, `batch-audit`, `impact`, `mitigate`, `study` or `demo` into one HTML file (default `<result-dir>/report.html`). The file contains:
- the "software emulation, not hardware" disclaimer, plus a random-weights notice for `demo` results;
- a manifest summary: experiment id, package version, git commit, model and revision, environment, seed and wall time;
- the recorded command and the `reproduce --diff` command;
- validity checks and the key tables from `summary.json`;
- the full `report.md`, with every figure embedded as base64 PNG.

It needs no network to view: no CDN, web fonts or scripts. Hyperlinks in `report.md` stay links. The result directory is only read. No model or torch is loaded.

| Option | Default | Notes |
| --- | --- | --- |
| `--out` | `<result-dir>/report.html` | Relative links in `report.md` (for example `demo` section links) resolve only next to the result directory |

```bash
systolic-drift report results/conformance/experiment_20261203T214834Z_dd7f7813 --out conformance.html
```

## configs

| Option | Effect |
| --- | --- |
| `--set NAME` | Show one configuration set |
| `--json` | JSON output |

## reproduce

```bash
systolic-drift reproduce <experiment_dir> [--output-root DIR] [--dry-run] [--diff] [--rtol R] [--atol A] [-- overrides...]
```

The command:
1. Reads `manifest.json` and rebuilds the recorded command. Manifests written since v1.0 store the subcommand and argv. Earlier manifests store a `python scripts/run_*.py ...` string, and that is supported too.
2. Pins the model revision the manifest resolved, if the command did not pin one.
3. Writes into `--output-root` (default `./systolic-drift-results/reproduced`).
4. With `--diff`, compares the new directory with the original. Exit code 1 means they differ.

Arguments after `--` are appended to the recorded command. argparse keeps the last value, so they override recorded options:

```bash
systolic-drift reproduce results/model_impact/experiment_20261203T213953Z_45b63a62 --diff
systolic-drift reproduce <dir> -- --device mps --no-figures
systolic-drift reproduce <dir> --dry-run        # print the command only
```

## diff

```bash
systolic-drift diff <dir_a> <dir_b> [--rtol R] [--atol A] [--include-wall] [--json]
```

Compares every top-level CSV row by row:
- numeric cells pass when `abs(a - b) <= atol + rtol * abs(a)` (NaN equals NaN);
- other cells must match exactly;
- wall-clock and run-identity columns are skipped unless `--include-wall` is given.

The default tolerance is 0 for both `--rtol` and `--atol`.
