# Getting started

## Requirements

- Python 3.10 to 3.13. `.python-version` pins 3.12 for development.
- [uv](https://docs.astral.sh/uv/) for environments and the lock file.
- macOS on Apple Silicon or Linux. Devices are `cpu` and `mps`. CUDA is never used, and on Linux the lock resolves CPU-only PyTorch wheels.
- Experiments that load a model need about 270 MB of disk for `HuggingFaceTB/SmolLM2-135M` (downloaded on first use).

## Install

```bash
git clone https://github.com/BhargavKumarNath/SystolicDrift-Reliability
cd SystolicDrift-Reliability
uv sync                          # .venv with locked runtime and dev dependencies
uv run systolic-drift --version  # systolic-drift 1.1.0
```

`uv run python -m systolic_drift` is equivalent to `uv run systolic-drift`.

To install the package into another environment, build a wheel with `uv build` and install `dist/systolic_drift-*.whl`. The prompt sets ship inside the wheel, so an installed wheel runs without the repository.

## Check the install

```bash
uv run pytest                                  # offline, tiny local models
SYSTOLIC_DRIFT_RUN_SLOW=1 uv run pytest -m slow  # 3 tests that load SmolLM2-135M
```

The offline suite collects 570 tests. 567 pass, and the 3 slow tests are skipped unless `SYSTOLIC_DRIFT_RUN_SLOW=1` is set.

## First run, no download

`demo` builds a small random-weight Llama (4 layers, hidden size 128) and a byte-level tokenizer in memory and runs four experiments with the same code as the full commands: an execution-path audit, a batch-invariance check, a format ladder (BF16, FP8, MXFP8, MXFP4, NVFP4) and a selective-precision search:

```bash
uv run systolic-drift demo --html
```

It takes about 16 s and 0.4 GB peak RSS on an M1 CPU, and writes `./systolic-drift-results/demo/experiment_<UTC time>_<hash>/` with one subdirectory per experiment, a compact `report.md` and, with `--html`, a self-contained `report.html`. The weights are random, so the numbers demonstrate the method and are not findings about real LLMs. A committed sample is in `results/demo/`.

## First run, one matmul

This runs one matmul on a simulated 16x16 weight-stationary array, with FP8 E4M3 operands and BF16 accumulation:

```bash
uv run systolic-drift simulate --input-dtype fp8_e4m3 --acc-dtype bf16 \
    --dataflow weight_stationary --array-size 16x16
```

The output has three separately labelled sections:
- numerical error against FP64 references;
- simulated cycles;
- measured NumPy wall time.

Add `--json` for machine-readable output.

## First run with a model

This asks whether a BF16 model or token-by-token KV-cache decode changes per-token log-probabilities relative to an FP32 full forward:

```bash
uv run systolic-drift audit --revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2 \
    --generate-tokens 16 \
    --candidate decode:prefill=1 --candidate bf16:dtype=bfloat16
```

Results go to `./systolic-drift-results/conformance/experiment_<UTC time>_<hash>/` unless `--output-root` is given. Start with `report.md` in that directory, or pass `--html` (or run `systolic-drift report <dir>` later) for a single self-contained `report.html`. [results-format.md](results-format.md) describes every file.

To run this on your own Llama-family checkpoint, pass `--model <local dir or Hub id>`. [bring-your-own-model.md](bring-your-own-model.md) covers supported architectures, custom prompts and troubleshooting.

Pin `--revision` to a commit when results must be reproducible. Without it the Hub's current `main` is used, and the resolved commit is recorded in `manifest.json`.

## Time and memory per experiment

These are the canonical runs on an Apple M1 (8 GB, CPU, FP32 model). Times are v1.0 wall-clock from `results/benchmarks/v1_0_reproduction.json` unless marked. Peak memory is the peak RSS recorded when the canonical result was produced.

| Command | Default workload | Wall time | Peak memory |
| --- | --- | ---: | ---: |
| `demo` | Random-weight 4-layer model; audit, batch-audit, 5-format ladder, 15-plan mitigate | 16 s (v1.1, measured 2026-12-02) | 0.4 GB |
| `simulate` | One 16 x 256 x 256 matmul | under 1 s | small |
| `study` | 138-row matmul study, no model | about 1.5 s | small |
| `ablation --source huggingface` | 144 configurations on two middle-layer (15) projections | 3.7 s | not recorded |
| `impact` | 60 interventions (3 layers x 4 projections x 5 configs) | 38 s | 1.1 GB |
| `impact --config-set v0.4 --projections q_proj,down_proj --max-interventions 108` | 108 interventions | 75 s | 1.2 to 1.5 GB |
| `batch-audit` | 114 contexts, 132 comparisons | 50 s | 1.4 GB |
| `batch-audit --device mps` | same | 165 s (before the v1.0 speedups) | 1.9 GB |
| `audit` (canonical 10 candidates, 2 emulated, 3 on MPS) | 8 prompts + 16 tokens | 243 s | 2.2 GB (2.6 to 2.7 GB on CPU-only runs) |
| `mitigate` | 3 families, all 210 projections | 32 min | 1.8 GB |
| `mitigate --families <one>` | 1 family | 8.5 to 17.5 min (before the v1.0 speedups) | under 1.8 GB |

On an 8 GB machine, each limit below fails fast before the model runs:

| Command | Option | Default |
| --- | --- | --- |
| `impact` | `--max-interventions` | 64 |
| `batch-audit` | `--max-batch-tokens` (batch size x padded length per forward) | 1024 |
| `mitigate` | `--max-plans` | 96 |
| `audit` | `--max-host-logit-elements` | 64M float32 values, 256 MB |

## Prompt files

Prompt files are JSON Lines. Each line is an object with a unique string `id` and a non-empty `text`:

```json
{"id": "capital", "text": "The capital of France is"}
```

Prompts are tokenised one at a time (no padding) and truncated to `--max-seq-len` tokens (default 32). Two sets are packaged:

| Set | Prompts | Default for |
| --- | ---: | --- |
| `smoke_v0_2.jsonl` | 4 | `impact`, `mitigate` calibration |
| `batch_v0_3.jsonl` | 8 | `batch-audit`, `audit`, `mitigate` held-out (minus the 4 shared ids) |

Raw prompt text is written to disk only with `--store-prompt-text`. Token ids are always written, and they decode back to the prompts.

## Next

- [bring-your-own-model.md](bring-your-own-model.md) to run on your own checkpoint.
- [cli-reference.md](cli-reference.md) for every option.
- [methods/](README.md#methods) for what each experiment measures.
- [development.md](development.md) before changing code.
