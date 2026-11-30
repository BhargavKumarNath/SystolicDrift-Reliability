# SystolicDrift

[![Python 3.10+](figures/badges/python.svg)](https://www.python.org/)
[![NumPy 1.24+](figures/badges/numpy.svg)](https://numpy.org/)
[![PyTorch 2.1+](figures/badges/pytorch.svg)](https://pytorch.org/)
[![Model SmolLM2-135M](figures/badges/model.svg)](https://huggingface.co/HuggingFaceTB/SmolLM2-135M)
[![Tests 507 passed](figures/badges/tests.svg)](docs/development.md#tests)
[![Experiments 144 runs](figures/badges/experiments.svg)](docs/findings/systolic-ablation.md)
[![License MIT](figures/badges/license.svg)](LICENSE)
[![CI](https://github.com/BhargavKumarNath/SystolicDrift-Reliability/actions/workflows/ci.yml/badge.svg)](https://github.com/BhargavKumarNath/SystolicDrift-Reliability/actions/workflows/ci.yml)
[![Numerical regression](https://github.com/BhargavKumarNath/SystolicDrift-Reliability/actions/workflows/numerical-regression.yml/badge.svg)](https://github.com/BhargavKumarNath/SystolicDrift-Reliability/actions/workflows/numerical-regression.yml)

SystolicDrift measures how low-precision arithmetic choices change what an LLM computes:
- operand format (BF16, FP8, MXFP4, NVFP4);
- accumulator width and reduction order;
- batch shape;
- execution path.

It emulates each choice bit-exactly in NumPy, splices the result into a real Hugging Face model through PyTorch forward hooks, and reports the effect on logits, greedy predictions and per-token log-probabilities.

Every measurement is gated on bitwise determinism and a bitwise control run. Every canonical result is committed and re-checked nightly in CI.

**Stack:** Python 3.10 to 3.13, NumPy, PyTorch (CPU and Apple MPS), Hugging Face Transformers, uv, GitHub Actions.

## Results

All results are on SmolLM2-135M, on a MacBook Air M1 with 8 GB. The arithmetic is software emulation, not a hardware measurement.

| Question | Result | Details |
| --- | --- | --- |
| Cheapest accumulator plan within a KL <= 1e-2, flips <= 5% budget? | BF16 chunked accumulation, with FP32 on just 2 of 210 projections: **8.76 adder bits per MAC vs 24 for FP32 (36%)**. It held on held-out prompts | [selective precision](docs/findings/selective-precision.md) |
| Does a BF16 model change RL importance ratios vs an FP32 trainer? | Yes. **2.5% of tokens fall outside the PPO clip range from numerics alone**, and the worst ratio is 0.19. FP32 KV-cache decode, chunked prefill or MPS move log-probs by at most 8.7e-5 nats | [log-prob conformance](docs/findings/logprob-conformance.md) |
| Is a request's output independent of its batch? | On CPU, **bitwise identical at batch sizes 1 to 8**. On MPS, not, starting at `k_proj`. Padding and chunked prefill change logits on both. 0 greedy flips in 264 comparisons | [batch invariance](docs/findings/batch-invariance.md) |
| Does one projection's arithmetic reach the logits? | Mostly it attenuates (logit/projection error ratio 0.03 to 0.89). Layer-29 `down_proj` amplifies 1.6x to 2.8x and caused all 8 observed flips | [projection impact](docs/findings/projection-impact.md) |
| FP8 accumulation vs FP8 operand quantisation? | Quantisation dominates. Hopper-inspired 14-bit accumulation at `N_C = 128` is 1.35e-4 vs 2.46e-2 for quantisation. Kahan cuts BF16 accumulation error 13x | [arithmetic formats](docs/findings/arithmetic-formats.md) |
| How much do dataflow and loop order matter? | BF16 accumulation error spreads 2.0x to 2.7x across schedules. The fastest schedule (12,032 cycles) is the least accurate | [systolic ablation](docs/findings/systolic-ablation.md) |

| Engineering metric | Value |
| --- | --- |
| Vectorised systolic engine vs cycle-stepped reference | **70x to 86x** per matmul, bitwise identical outputs and counters |
| End-to-end re-runs of every canonical experiment | 1.3x to 8.7x faster, **identical at zero tolerance** |
| Largest experiment | 210 projections emulated at once. 64 plan evaluations plus 840 single-projection profiles in 32 min |
| Peak memory | 2.2 GB RSS for the largest canonical run (10-path conformance), on an 8 GB machine |
| Tests | 507 offline tests, plus 3 on the real model. CI covers Python 3.10 to 3.13 on Ubuntu, and macOS arm64 |
| Regression CI | 13 shards re-run every committed experiment nightly, and gate it against the canonical result with calibrated tolerances |

![Pareto frontier for BF16-operand accumulation strategies](figures/v05_pareto_bf16_accumulation.png)

## Architecture

```text
  prompts.jsonl            HF checkpoint (Llama family, pinned revision)
       │                          │
       ▼                          ▼
  tokenize ──► token ids ──► PyTorch model (cpu | mps; fp32 | bf16 | fp16)
                                  │
                 forward hooks on nn.Linear (q/k/v/o/gate/up/down)
                                  │  x ──► host fp32
                                  ▼
            ┌───────────────── Core (NumPy only) ─────────────────┐
            │ SystolicArraySimulator  cycle-stepped | vectorized   │
            │ MatmulEmulator = quantize_operand + accumulator      │
            │   formats: BF16, FP8, MXFP4/8, NVFP4                 │
            │   accumulators: RNE, Kahan, SR, chunked, Hopper, FP64│
            │ cost.matmul_cost (exact analytical counts)           │
            └──────────────────────────┬───────────────────────────┘
                                       │ cast, add bias once, restore on device
                                       ▼
            logits, hidden states ──► metrics (KL, flips, log-prob deltas,
                                      bitwise digests, Pareto frontiers)
                                       │
                                       ▼
            experiment_<ts>_<hash>/  manifest.json · summary.json · *.csv · report.md
                                       │
                       systolic-drift reproduce / diff  ◄── CI gates
```

| Design choice | Trade-off |
| --- | --- |
| Emulation in NumPy, not native kernels | Profiling shows the emulator is 48% of the slowest run, so a native kernel is capped below 2x by Amdahl's law. Rust would add a toolchain and a second implementation to keep bitwise equal. Deferred |
| Two simulator engines | The cycle-stepped engine is the readable specification. The vectorised engine is tested bitwise against it in every dataflow, dtype and special-value case |
| Bitwise control before any metric | Each hook replays the original output through the same restore path and must match the baseline exactly. That costs one extra forward per target, and it proves the measured effect comes from the arithmetic |
| Separate columns for error, `sim_` cycles, `cost_` and `wall_` | Prevents comparing simulated cycles with measured time. Analytical cost is never presented as hardware latency |
| Core and Analysis import without torch | Enforced by `tests/test_architecture.py`. The Core runs offline in any NumPy environment |
| Llama family only, explicit module paths | Other architectures fail with `UnsupportedModelError` instead of being partially analysed |

Details: [docs/architecture.md](docs/architecture.md).

## Quickstart

Install with uv (Python 3.12 from `.python-version`) and run the same checks CI runs:

```bash
git clone https://github.com/BhargavKumarNath/SystolicDrift-Reliability
cd SystolicDrift-Reliability
uv sync
uv run ruff check . && uv run ruff format --check .
uv run pytest                                    # 507 passed, 3 skipped (offline)
SYSTOLIC_DRIFT_RUN_SLOW=1 uv run pytest -m slow  # downloads SmolLM2-135M (about 270 MB)
```

An offline matmul on the simulated array, with no model:

```bash
uv run systolic-drift simulate --input-dtype fp8_e4m3 --acc-dtype bf16 --array-size 16x16
```

A model-level check, comparing per-token log-probs under KV-cache decode and a BF16 model against an FP32 full forward. It takes 28 s and 1.9 GB peak RSS on an M1, and reproduces the canonical deltas for these two paths:

```bash
uv run systolic-drift audit --revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2 \
    --generate-tokens 16 --candidate decode:prefill=1 --candidate bf16:dtype=bfloat16
```

To re-run a committed experiment from its manifest and diff it against the original:

```bash
uv run systolic-drift reproduce results/model_impact/experiment_20261128T150446Z_cd7dfd45 --diff
```

Time and memory per command are in [docs/getting-started.md](docs/getting-started.md#time-and-memory-per-experiment).

## Capabilities

| Command | Question | Method | Findings |
| --- | --- | --- | --- |
| `simulate`, `ablation` | How do dataflow, loop order and accumulator change matmul drift? | [method](docs/methods/systolic-ablation.md) | [findings](docs/findings/systolic-ablation.md) |
| `impact` | How does one emulated projection propagate to the logits? | [method](docs/methods/projection-impact.md) | [findings](docs/findings/projection-impact.md) |
| `batch-audit` | Is a request bitwise invariant to batch, padding and prefill? | [method](docs/methods/batch-invariance.md) | [findings](docs/findings/batch-invariance.md) |
| `impact --config-set`, `study` | Format error vs accumulation error for MX, NVFP4, FP8, Hopper-inspired | [method](docs/methods/arithmetic-formats.md) | [findings](docs/findings/arithmetic-formats.md) |
| `mitigate` | Cheapest evaluated plan within an error budget | [method](docs/methods/selective-precision.md) | [findings](docs/findings/selective-precision.md) |
| `audit` | Per-token log-prob mismatch between execution paths | [method](docs/methods/logprob-conformance.md) | [findings](docs/findings/logprob-conformance.md) |
| `reproduce`, `diff`, `configs` | Re-run, compare and list configurations | [CLI reference](docs/cli-reference.md) | |

## Documentation

| Read | For |
| --- | --- |
| [docs/getting-started.md](docs/getting-started.md) | Install, first runs, time and memory per experiment |
| [docs/cli-reference.md](docs/cli-reference.md) | Every subcommand, option, default and exit code |
| [docs/python-api.md](docs/python-api.md) | Scripting experiments, using the Core directly |
| [docs/architecture.md](docs/architecture.md) | Layers, data flow, simulator and emulator design, hook contract, what is not implemented |
| [docs/results-format.md](docs/results-format.md) | Result directories, manifests, CSV columns |
| [docs/ci.md](docs/ci.md) | Workflows, regression shards, gate scripts, how tolerances were calibrated |
| [docs/development.md](docs/development.md) | Tests, adding a capability, regenerating results |
| [docs/methods/](docs/README.md#methods), [docs/findings/](docs/README.md#findings) | Each experiment's procedure and measured results |
| [CHANGELOG.md](CHANGELOG.md) | Version history |

## Repository layout

```text
src/systolic_drift/        Core (NumPy), analysis, PyTorch runtime, reporting, cli/
scripts/                   Experiment runners, figure generation, benchmark, ci/ (comparator, gates)
tests/                     Offline suite on tiny local Llama models, plus slow real-model tests
results/                   Committed canonical results and the CI runner reference
figures/                   Generated charts and README badges
docs/                      Reference, methods and findings
.github/                   Workflows and the shared setup action
```

## Scope

- **Software emulation of published arithmetic rules.** No result is validated against Hopper, Blackwell or any accelerator. "Hopper-inspired" means a model derived from the DeepSeek-V3 paper, with its unstated details exposed as parameters.
- **One model, one machine.** All results are on SmolLM2-135M, CPU and MPS, teacher-forced. A no-flip result is a negative result for that workload, not a safety claim.
- **No CUDA.** Linux installs CPU-only PyTorch wheels.

This repository extends [SystolicDrift v0.1.0](https://github.com/BhargavKumarNath/SystolicDrift), the original cycle-stepped simulator, to full-model propagation, batch invariance, block-scaled formats, mitigation and conformance. MIT licensed.
