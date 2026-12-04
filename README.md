# SystolicDrift Reliability

[![PyPI](https://img.shields.io/pypi/v/systolic-drift)](https://pypi.org/project/systolic-drift/)
[![Python 3.10+](figures/badges/python.svg)](https://www.python.org/)
[![NumPy 1.24+](figures/badges/numpy.svg)](https://numpy.org/)
[![PyTorch 2.1+](figures/badges/pytorch.svg)](https://pytorch.org/)
[![Model SmolLM2-135M](figures/badges/model.svg)](https://huggingface.co/HuggingFaceTB/SmolLM2-135M)
[![Tests 567 passed](figures/badges/tests.svg)](CONTRIBUTING.md#setup-and-tests)
[![Experiments 144 runs](figures/badges/experiments.svg)](docs/findings/systolic-ablation.md)
[![License MIT](figures/badges/license.svg)](LICENSE)
[![CI](https://github.com/BhargavKumarNath/SystolicDrift-Reliability/actions/workflows/ci.yml/badge.svg)](https://github.com/BhargavKumarNath/SystolicDrift-Reliability/actions/workflows/ci.yml)
[![Numerical regression](https://github.com/BhargavKumarNath/SystolicDrift-Reliability/actions/workflows/numerical-regression.yml/badge.svg)](https://github.com/BhargavKumarNath/SystolicDrift-Reliability/actions/workflows/numerical-regression.yml)

**A testing tool that shows when the computer arithmetic inside a large language model (LLM) changes its answers.**

[Overview](#overview) · [Key findings](#key-findings) · [Results](#results) · [Try it](#try-it-in-60-seconds) · [Architecture](#architecture) · [For developers](#for-developers) · [Scope](#scope)

## Overview

AI models like the ones behind chatbots do billions of multiplications and additions for every word they produce. To run faster and cheaper, companies do this maths with **less precise numbers**, add them up **in a different order**, or **process many users' requests together**. Each of these can slightly change the result, and sometimes the change is large enough to alter what the model says or how it is trained.

This project measures those changes. It takes a real open-source model, swaps in different kinds of arithmetic, and reports how far the output moves.

**The question it answers:** where can you safely save computing cost, and where do you need full precision?

**What the project includes:**

- A command-line tool and Python library that works on a real Hugging Face model, and on your own Llama-family model.
- A from-scratch simulation of low-precision number formats and of a systolic array (the grid of multiply-and-add units used in AI chips).
- Experiments whose results anyone can re-run and compare, number for number.
- Automated tests and nightly checks on GitHub that catch any unintended change in results.

**Technical areas:** Python, PyTorch, NumPy, LLM inference internals, floating-point arithmetic, performance optimisation, experiment design, testing and CI/CD.

All arithmetic is simulated in software on a laptop. **No result is a measurement of real AI hardware.**

## Key findings

Measured on SmolLM2-135M, a small open-source language model, on a MacBook Air M1 with 8 GB of memory.

| Finding | What it means |
| --- | --- |
| Extra precision on **2 of 210** internal operations met the declared accuracy target, at **36%** of the estimated cost of using it everywhere | Spending precision only where it matters can be much cheaper |
| A model stored in the 16-bit BF16 format put **2.5%** of words outside the tolerance that a common training method (PPO) allows | Rounding alone can look like a real change in the model's behaviour during training |
| Grouping requests together gave **bit-for-bit identical** results on the CPU, and never on the Apple GPU | The same input can give slightly different numbers depending on how and where it runs |
| The speed-up work made the core simulator **70x to 86x** faster with identical results | Faster experiments, with no change to any number |

## Results

| Question | Result | Details |
| --- | --- | --- |
| Cheapest accumulator plan within a KL <= 1e-2, flips <= 5% budget? | BF16 chunked accumulation, with FP32 on just 2 of 210 projections: **8.76 adder bits per MAC vs 24 for FP32 (36%)**. It held on held-out prompts | [selective precision](docs/findings/selective-precision.md) |
| Does a BF16 model change RL importance ratios vs an FP32 trainer? | Yes. **2.5% of tokens fall outside the PPO clip range from numerics alone**, and the worst ratio is 0.19. FP32 KV-cache decode, chunked prefill or MPS move log-probs by at most 8.7e-5 nats | [log-prob conformance](docs/findings/logprob-conformance.md) |
| Is a request's output independent of its batch? | On CPU, **bitwise identical at batch sizes 1 to 8**. On MPS, not, starting at `k_proj`. Padding and chunked prefill change logits on both. 0 greedy flips in 264 comparisons | [batch invariance](docs/findings/batch-invariance.md) |
| Does one projection's arithmetic reach the logits? | Mostly it attenuates (logit/projection error ratio 0.03 to 0.89). Layer-29 `down_proj` amplifies 1.6x to 2.8x and caused all 8 observed flips | [projection impact](docs/findings/projection-impact.md) |
| FP8 accumulation vs FP8 operand quantisation? | Quantisation dominates. Hopper-inspired 14-bit accumulation at `N_C = 128` is 1.35e-4 vs 2.46e-2 for quantisation. Kahan cuts BF16 accumulation error 13x | [arithmetic formats](docs/findings/arithmetic-formats.md) |
| How much do dataflow and loop order matter? | BF16 accumulation error spreads 2.0x to 2.7x across schedules. The fastest schedule (12,032 cycles) is the least accurate | [systolic ablation](docs/findings/systolic-ablation.md) |

<details>
<summary><b>Glossary</b></summary>

| Term | Meaning |
| --- | --- |
| Token | A word or piece of a word that the model reads or writes |
| FP32, BF16, FP16, FP8, MXFP4, NVFP4 | Ways of storing numbers, from 32 bits down to 4. Fewer bits are cheaper and less precise |
| Accumulator | The running total used while adding up many products |
| Projection | One large matrix multiplication inside the model. This model has 210 of the kind studied |
| Log-probability, KL | How confident the model is in each possible next token, and how far two sets of confidences differ |
| Greedy flip | The model's most likely next token changed |
| PPO clip range | The limit a popular reinforcement-learning method puts on how much a probability ratio counts in one update |
| Bitwise identical | Exactly the same, down to the last binary digit |
| CPU, MPS | The laptop's main processor and its Apple GPU |

</details>

### Charts

<table>
<tr>
<td width="50%"><img src="figures/v10_conformance_logprob_mismatch.png" alt="Per-token log-prob mismatch by execution path"><br><b>Which changes move the model's probabilities?</b><br>Changing how the model runs (full precision, FP32) barely moves them (below 1e-4 nats, a unit of log-probability). Switching to the 16-bit BF16 format moves them about 7,000x more. <a href="docs/findings/logprob-conformance.md">Details</a></td>
<td width="50%"><img src="figures/v05_pareto_bf16_accumulation.png" alt="Pareto frontier for BF16-operand accumulation plans"><br><b>Cost against accuracy</b><br>Each point is a plan for where to spend extra precision. Lower and further left is better. The selected plan also held on new prompts. <a href="docs/findings/selective-precision.md">Details</a></td>
</tr>
<tr>
<td width="50%"><img src="figures/v03_bitwise_invariance_by_dimension.png" alt="Bitwise invariance by dimension, CPU vs MPS"><br><b>Does batching change the output?</b><br>Grouping requests together changes nothing on the CPU, but changes results on the Apple GPU (MPS). Padding and splitting the prompt change them on both. <a href="docs/findings/batch-invariance.md">Details</a></td>
<td width="50%"><img src="figures/v04_format_error_ladder.png" alt="Operand-format error ladder"><br><b>Smaller number formats, bigger error</b><br>Error grows 131x from BF16 to the 4-bit MXFP4 format. The 4-bit formats changed the model's top choice 11 times in 480 positions. <a href="docs/findings/arithmetic-formats.md">Details</a></td>
</tr>
<tr>
<td width="50%"><img src="figures/v02_injected_error_vs_kl.png" alt="Injected projection error vs model-level KL"><br><b>A small error is not always harmless</b><br>The size of an error inside one layer does not predict its effect on the output. One late layer (layer-29 <code>down_proj</code>) has 21x to 14,000x the impact of other targets despite a smaller injected error. <a href="docs/findings/projection-impact.md">Details</a></td>
<td width="50%"><img src="figures/v04_hopper_promotion_interval.png" alt="Hopper-inspired accumulation error vs FP32 promotion interval"><br><b>Keeping long sums accurate</b><br>Periodically moving a running total into higher precision (every <code>N_C</code> products) stops the error growing with the length of the sum (K). Without it, error reaches about 30x at K = 4096. <a href="docs/findings/arithmetic-formats.md">Details</a></td>
</tr>
<tr>
<td colspan="2"><img src="figures/v05_sensitivity_heatmap.png" alt="Single-projection sensitivity to BF16 accumulation across all 210 projections"><br><b>Where the model is fragile</b><br>Each of the model's 210 internal matrix multiplications was tested alone. A few are far more sensitive: ten carry 84% to 92% of the total effect, and <code>down_proj</code> layers carry 56% to 71%, and attention layers only 2.6% to 6.7%. <a href="docs/findings/selective-precision.md">Details</a></td>
</tr>
</table>

### Technical summary by what was changed

| Axis | Measured by | Finding on SmolLM2-135M (Apple M1, 8 GB) |
| --- | --- | --- |
| Operand format | `impact --config-set v0.4-formats`, `study` | Median injected projection error rises **131x** from BF16 (1.09e-3) to MXFP4 (1.43e-1). MXFP4 and NVFP4 each cause 11 greedy flips in 480 positions, BF16 none. [Findings](docs/findings/arithmetic-formats.md) |
| Accumulator precision | `mitigate` | Chunked BF16 accumulation with FP32 on **2 of 210 projections** meets the KL <= 1e-2, flips <= 5% budget at 8.76 adder bits per MAC, **36%** of uniform FP32 (24), and holds on held-out prompts. [Findings](docs/findings/selective-precision.md) |
| Reduction order | `simulate`, `ablation` | Under BF16 accumulation, dataflow and loop order spread matmul error **2.0x to 2.7x**: rel L2 0.0195 for a sequential full-K chain vs 0.0072 for 16x16 chunks on `down_proj`. [Findings](docs/findings/systolic-ablation.md) |
| Batch shape | `batch-audit` | At batch sizes 2, 4 and 8, a request is **bitwise identical** to running alone on CPU (14 of 14 comparisons) and never on MPS (0 of 14). No greedy flips on either. [Findings](docs/findings/batch-invariance.md) |
| Execution path | `audit` | A BF16 model moves **2.5%** of tokens outside the PPO clip range (abs(ratio - 1) > 0.2) against an FP32 reference. FP32 KV-cache decode, chunked prefill and MPS move log-probs by at most 8.7e-5 nats. [Findings](docs/findings/logprob-conformance.md) |

## Try it in 60 seconds

The demo builds a tiny stand-in model on your machine, so no model is downloaded.

Install from [PyPI](https://pypi.org/project/systolic-drift/) (Python 3.10 or newer):

```bash
pip install systolic-drift
systolic-drift demo --html
```

Or run it from a clone with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/BhargavKumarNath/SystolicDrift-Reliability
cd SystolicDrift-Reliability
uv sync
uv run systolic-drift demo --html
open systolic-drift-results/demo/experiment_*/report.html
```

`open` is macOS; use `xdg-open` on Linux. It takes about 16 s on an M1 CPU. The stand-in model has random weights, so its numbers show how the tool works and are not findings about real LLMs.

To view results without running anything, see a committed [demo result](results/demo/experiment_20261203T214837Z_9e045183) (open its `report.html`) or a [sample report](docs/samples/conformance-report.html) from a real experiment. GitHub shows HTML as source, so download the file and open it in a browser. To use your own model, see [bring your own model](docs/bring-your-own-model.md).

## Engineering quality

| Engineering metric | Value |
| --- | --- |
| Vectorised systolic engine vs cycle-stepped reference | **70x to 86x** per matmul, bitwise identical outputs and counters |
| End-to-end re-runs of every canonical experiment | 1.3x to 8.7x faster, **identical at zero tolerance** |
| Largest experiment | 210 projections emulated at once. 64 plan evaluations plus 840 single-projection profiles in 32 min |
| Peak memory | 2.2 GB RSS for the largest canonical run (10-path conformance), on an 8 GB machine |
| Tests | 567 offline tests, plus 3 on the real model. CI tests Python 3.10 and 3.13 on Ubuntu, and 3.12 on macOS arm64 |
| Regression CI | 4 jobs re-run every committed experiment nightly and on every code change, and gate it against the canonical result with calibrated tolerances |

## Architecture

The tool runs the real model, replaces one or more of its calculations with the simulated version, checks that the test itself is trustworthy, then measures the difference.

```mermaid
flowchart TB
    subgraph runtime["① Runtime · PyTorch on CPU or MPS"]
        direction LR
        inputs["HF checkpoint<br/>+ prompt sets"] --> variants["Execution variants<br/>batch · padding · prefill<br/>KV decode · dtype"] --> model["Llama forward<br/>30 layers · 210 projections"] --> hook["nn.Linear hook<br/>swap in emulated output"]
    end

    subgraph core["② Core · NumPy only, bit-exact"]
        direction LR
        formats["Operand formats<br/>BF16 · FP8 · MXFP4/8 · NVFP4"] --> acc["Accumulators<br/>RNE · chunked · Kahan<br/>SR · Hopper-inspired"] ---|"or"| sim["Systolic simulator<br/>WS / OS · vectorised<br/>+ cycle reference"] -.-> cost["Analytical cost<br/>adder bits · state bits<br/>cycles"]
    end

    subgraph analysis["③ Analysis · NumPy only"]
        direction LR
        gates["Validity gates<br/>determinism ·<br/>bitwise control"] --> metrics["Metrics<br/>KL · greedy flips<br/>log-prob ratios"] --> pareto["Pareto frontier<br/>vs declared<br/>error budgets"]
    end

    subgraph outputs["④ Outputs"]
        direction LR
        results["Result directory<br/>manifest · CSVs · report"] --> ci["Nightly CI · 4 jobs<br/>reproduce, then gate"]
    end

    runtime <-->|"x, W as FP32  ⇄  emulated y"| core
    core -->|"cost per plan"| analysis
    runtime -->|"logits, hidden states"| analysis
    analysis --> outputs

    classDef rt fill:#fde8dc,stroke:#e8683a,color:#3a1608
    classDef np fill:#dceafb,stroke:#2b78d6,color:#0b2540
    classDef an fill:#daf3ea,stroke:#1aa37a,color:#08301f
    classDef io fill:#eeeeee,stroke:#777777,color:#111111
    class inputs,variants,model,hook rt
    class formats,acc,sim,cost np
    class gates,metrics,pareto an
    class results,ci io
    style runtime fill:transparent,stroke:#e8683a
    style core fill:transparent,stroke:#2b78d6
    style analysis fill:transparent,stroke:#1aa37a
    style outputs fill:transparent,stroke:#777777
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

## For developers

Install with uv (Python 3.12 from `.python-version`) and run the same checks CI runs:

```bash
git clone https://github.com/BhargavKumarNath/SystolicDrift-Reliability
cd SystolicDrift-Reliability
uv sync
uv run ruff check . && uv run ruff format --check .
uv run pytest                                    # 567 passed, 3 skipped (offline)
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
uv run systolic-drift reproduce results/model_impact/experiment_20261203T213953Z_45b63a62 --diff
```

Time and memory per command are in [docs/getting-started.md](docs/getting-started.md#time-and-memory-per-experiment).

### Commands

| Command | Question | Method | Findings |
| --- | --- | --- | --- |
| `demo` | What does every experiment produce? Runs audit, batch-audit, a format ladder and mitigate on a random-weight model, offline, in about 16 s | [CLI reference](docs/cli-reference.md#demo) | [sample](results/demo) |
| `simulate`, `ablation` | How do dataflow, loop order and accumulator change matmul drift? | [method](docs/methods/systolic-ablation.md) | [findings](docs/findings/systolic-ablation.md) |
| `impact` | How does one emulated projection propagate to the logits? | [method](docs/methods/projection-impact.md) | [findings](docs/findings/projection-impact.md) |
| `batch-audit` | Is a request bitwise invariant to batch, padding and prefill? | [method](docs/methods/batch-invariance.md) | [findings](docs/findings/batch-invariance.md) |
| `impact --config-set`, `study` | Format error vs accumulation error for MX, NVFP4, FP8, Hopper-inspired | [method](docs/methods/arithmetic-formats.md) | [findings](docs/findings/arithmetic-formats.md) |
| `mitigate` | Cheapest evaluated plan within an error budget | [method](docs/methods/selective-precision.md) | [findings](docs/findings/selective-precision.md) |
| `audit` | Per-token log-prob mismatch between execution paths | [method](docs/methods/logprob-conformance.md) | [findings](docs/findings/logprob-conformance.md) |
| `report`, `--html` | Render any result directory as one self-contained HTML file | [CLI reference](docs/cli-reference.md#report) | [sample](docs/samples/conformance-report.html) |
| `reproduce`, `diff`, `configs` | Re-run, compare and list configurations | [CLI reference](docs/cli-reference.md) | |

## Documentation

| Read | For |
| --- | --- |
| [docs/getting-started.md](docs/getting-started.md) | Install, first runs, time and memory per experiment |
| [docs/bring-your-own-model.md](docs/bring-your-own-model.md) | Supported architectures, every command on a local checkpoint or Hub id, custom prompts, troubleshooting |
| [docs/cli-reference.md](docs/cli-reference.md) | Every subcommand, option, default and exit code |
| [docs/python-api.md](docs/python-api.md) | Scripting experiments, using the Core directly |
| [docs/architecture.md](docs/architecture.md) | Layers, data flow, simulator and emulator design, hook contract, what is not implemented |
| [docs/results-format.md](docs/results-format.md) | Result directories, manifests, CSV columns |
| [docs/methods/](docs/methods), [docs/findings/](docs/findings) | Each experiment's procedure and measured results |
| [CHANGELOG.md](CHANGELOG.md) | Version history |
| [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) | Tests, CI, releasing, adding a capability, reporting a vulnerability |
| [CITATION.cff](CITATION.cff) | How to cite |

## Repository layout

```text
src/systolic_drift/        Core (NumPy), analysis, PyTorch runtime, reporting, cli/
scripts/                   Experiment runners, figure generation, benchmark, tiny checkpoint, ci/ (comparator, gates)
tests/                     Offline suite on tiny local Llama models, plus slow real-model tests
results/                   Committed canonical results, the demo sample and the CI runner reference
figures/                   Generated charts and README badges
docs/                      Reference, methods, findings and samples/ (rendered HTML reports)
.github/                   Workflows and the shared setup action
```

## Background

This project extends [SystolicDrift](https://github.com/BhargavKumarNath/SystolicDrift), my cycle-accurate systolic-array simulator, which measured error on isolated matrix multiplications. SystolicDrift Reliability runs against a real model. Its 144-run study is reproduced here at zero tolerance.

## Scope

- **Software emulation of published arithmetic rules.** No result is validated against Hopper, Blackwell or any accelerator. "Hopper-inspired" means a model derived from the DeepSeek-V3 paper, with its unstated details exposed as parameters.
- **One model, one machine.** All results are on SmolLM2-135M, CPU and MPS, teacher-forced. A no-flip result is a negative result for that workload, not a safety claim.
- **No CUDA.** Linux installs CPU-only PyTorch wheels.

MIT licensed.
