# SystolicDrift

> An LLM numerical reliability and execution analysis framework.

[![Python 3.10+](figures/badges/python.svg)](https://www.python.org/)
[![NumPy 1.24+](figures/badges/numpy.svg)](https://numpy.org/)
[![PyTorch 2.1+](figures/badges/pytorch.svg)](https://pytorch.org/)
[![Model SmolLM2-135M](figures/badges/model.svg)](https://huggingface.co/HuggingFaceTB/SmolLM2-135M)
[![Tests 507 passed](figures/badges/tests.svg)](#2-run-unit-tests-offline-safe)
[![Experiments 144 runs](figures/badges/experiments.svg)](docs/REPORT.md)
[![License MIT](figures/badges/license.svg)](LICENSE)
[![CI](https://github.com/BhargavKumarNath/SystolicDrift-Reliability/actions/workflows/ci.yml/badge.svg)](https://github.com/BhargavKumarNath/SystolicDrift-Reliability/actions/workflows/ci.yml)
[![Numerical regression](https://github.com/BhargavKumarNath/SystolicDrift-Reliability/actions/workflows/numerical-regression.yml/badge.svg)](https://github.com/BhargavKumarNath/SystolicDrift-Reliability/actions/workflows/numerical-regression.yml)

## Evolution

SystolicDrift began as a cycle-stepped systolic array simulator investigating numerical drift across hardware dataflows, accumulation precision, and execution schedules.

This repository is the next stage of that work. The original project established the numerical simulation foundation; this successor extends the investigation toward full-model numerical propagation, inference reproducibility (batch invariance), advanced accumulator and microscaling formats, numerical diagnostics, and mitigation and optimization.

- **Original project (`v0.1.0`):** [BhargavKumarNath/SystolicDrift](https://github.com/BhargavKumarNath/SystolicDrift)

---

## Performance, Usability and Conformance (`v1.0`)

`v1.0` turns the research code into a tool and adds one experiment:

- **`systolic-drift` CLI** with ten subcommands (`simulate`, `audit`, `impact`, `batch-audit`, `mitigate`, `study`, `ablation`, `configs`, `reproduce`, `diff`). Prompt sets ship inside the wheel. Every result directory can be re-run from its manifest at the recorded model revision and diffed against the original. Guide: [docs/USAGE.md](docs/USAGE.md).
- **Profiling-driven speedups with bitwise-identical results.** A vectorised systolic engine (the cycle-stepped engine stays as the tested reference) is 70x to 86x faster per matmul. Partition-based top-k is 10.6x faster. Every committed canonical experiment (v0.1 to v0.5) was re-run and matched at zero tolerance: v0.2 is 8.7x faster end to end, v0.1 8.0x, v0.4 3.5x, v0.5 1.3x. Rust was evaluated and **deferred**: after these fixes, the remaining emulator share caps any native kernel at under 2x (Amdahl).
- **Log-probability conformance** (`systolic-drift audit`). It scores identical tokens with identical weights on a reference path (CPU, FP32, full forward, as a trainer computes) and on candidate paths (KV-cache decode, chunked prefill, MPS, BF16/FP16 model, emulated arithmetic). It reports per-token `delta logp` and the implied importance ratio. It measures numerical mismatch only, not stale-policy effects.

### Results (`SmolLM2-135M`, 8 prompts + 16 greedy tokens, 281 scored tokens, every path bitwise run-to-run deterministic)

| Question | Finding |
| :--- | :--- |
| Do KV-cache decode, chunked prefill or MPS change FP32 log-probabilities? | Barely: at most `8.7e-5` nats, every ratio within `1 +/- 1e-4`, no greedy flips, KL below `1e-10`. Still not bitwise: 0 of 8 sequences have equal logits |
| BF16 model versus FP32 trainer | Mean abs delta `0.039` nats (about 7,000x the FP32 path effects), 61% of tokens with a ratio more than 1% from 1, **2.5% outside the PPO clip range from numerics alone**, worst ratio `0.19`, 6 of 281 greedy flips |
| FP16 model | About 10x smaller than BF16: mean abs delta `0.0038`, no token outside the clip range |
| Does decode or MPS add to BF16 mismatch? | Little: within 7% of BF16 alone |
| BF16 projection operands with FP32 accumulation (emulated, all 210 projections) | Mean abs delta `0.0068`, about one sixth of a BF16 model. With BF16 chunked accumulation instead: `0.061`, 5.3% outside the clip range |
| Which tokens are affected? | Low-probability ones: tokens with abs delta > 0.2 have median reference log-prob -3.6 to -6.9 (overall -0.76). Greedy tokens mismatch 2.3x to 2.8x less than prompt tokens on BF16 |

Full results: [docs/REPORT_V1_0.md](docs/REPORT_V1_0.md). Method: [docs/CONFORMANCE.md](docs/CONFORMANCE.md). Canonical output: [report](results/conformance/experiment_20261129T111645Z_fe110df5/report.md).

![Per-token log-probability mismatch by execution path](figures/v10_conformance_logprob_mismatch.png)

![Measured speedups with identical results](figures/v10_performance.png)

---

## Numerical Mitigation and Cost/Accuracy Optimisation (`v0.5`)

`v0.5` asks which execution configuration is cheapest for a declared error budget. Every plan replaces **all 210 decoder projections** of `SmolLM2-135M` at once, giving each projection its own `EmulatorConfig`, so selective precision (a cheap base everywhere, a better configuration on the most sensitive projections) can be measured end to end:

- **Execution plans** (`systolic_drift.plans`). A one-projection plan reproduces the v0.2 experiment exactly. A control with all 210 hooks replaying the original outputs is bitwise equal to the baseline.
- **Analytical cost model** (`systolic_drift.cost`): accumulator adder significand bits per MAC, accumulator state bits per output, FP32 promotion adds, weight storage bits including block scales. These are exact counts, not cycles, energy or area.
- **Pareto frontiers and error budgets** (`systolic_drift.pareto`). Budgets were declared before the run: `loose` KL <= 1e-2 and flips <= 5%; `moderate` 1e-3 and 2.5%; `strict` 1e-4 and 0 flips. Each family reports the cheapest *evaluated* plan within each budget.
- **Controls.** Every sweep has a sensitivity ranking from 840 single-projection runs and reverse controls that upgrade the *least* sensitive projections at equal k. Every frontier plan and every selection is re-validated on held-out prompts that share nothing with the calibration set.

### Results (software emulation; `SmolLM2-135M`, CPU, FP32, 210 of 210 projections, 41 plans + 23 held-out re-runs)

| Question | Finding |
| :--- | :--- |
| Cheapest plan for the `loose` budget with BF16 operands | BF16 accumulation in 16-element chunks plus FP32 accumulation in only `L9.down_proj` and `L29.down_proj` (1.7% of MACs): 8.76 adder bits/MAC versus 24 for uniform FP32, KL `5.5e-3`. It held on held-out prompts (KL `8.3e-3`, 4.9% flips, just under the 5% budget) |
| `moderate` budget | Needs uniform FP32 accumulation (KL `1.9e-4`, 0 flips). The best cheaper plan evaluated (chunked BF16 + FP32 on 32 projections) reached `1.15e-3` |
| `strict` budget | Unreachable with BF16 operands: even FP64 accumulation gives KL `4.0e-4`. The floor is operand rounding, not accumulation |
| Kahan compensation | Dominated: 32 adder bits/MAC and KL `2.0e-3`, worse than FP32 accumulation at 24 bits |
| Does the sensitivity ranking matter? | Yes. At equal k, upgrading the most sensitive projections beats the least sensitive by 1.5x to 36x in KL. Upgrading the 64 *least* sensitive BF16 projections changes KL by under 10% |
| Where is the sensitivity? | `down_proj` carries 56% to 71% of the summed single-projection KL; attention projections 3% to 7%; 10 of 210 projections carry 84% to 92% |
| FP8 promotion interval (Hopper-inspired) | Irrelevant at model level: every accumulator including FP64 gives KL `7.7e-2` to `9.0e-2`; operand quantisation is about 75x larger than accumulation error. No budget is met |
| Weight-only 4-bit formats on every projection | Break this 135M model: MXFP4 KL `0.95` (25/80 flips), NVFP4 `0.53`, MXFP8 `0.19`; MXFP8 on the 64 most sensitive projections still `0.28`. Only BF16 weights meet a budget |

The cost axis decides the answer. Chunked BF16 reduction is cheap in adder bits, but it holds two BF16 registers per output (32 bits, the same as FP32). On a register-state axis the frontier is instead the sequential base with a growing FP32 subset.

Full results: [docs/REPORT_V0_5.md](docs/REPORT_V0_5.md). Method, cost model, budgets and controls: [docs/MITIGATION.md](docs/MITIGATION.md). Canonical output: [report](results/mitigation/experiment_20261129T081501Z_cbab3aae/report.md).

![Pareto frontier for BF16-operand accumulation strategies](figures/v05_pareto_bf16_accumulation.png)

---

## Block-Scaled Formats and Accumulator Models (`v0.4`)

`v0.4` adds the arithmetic that low-precision LLM accelerators use and separates its two error sources: **operand quantisation** (the format) and **accumulation** (how products are summed). Every matmul is `EmulatorConfig(operand_format, accumulator)`, so experiments change one at a time:

- **Formats**, implemented from the specifications with hand-derived reference vectors:
  - OCP MX v1.0: MXFP4 (E2M1) and MXFP8 (E4M3 / E5M2), 32-element blocks, E8M0 power-of-two scales.
  - NVFP4: E2M1 elements, 16-element blocks with E4M3 scales and an FP32 per-tensor scale; 1D or 16x16 weight blocks.
  - Per-tensor scaled FP8.
- **Hopper-inspired FP8 accumulator.** A paper-derived emulator of the DeepSeek-V3 description: 32-product alignment, 14-bit products and accumulator, FP32 promotion every `N_C` products. **It is not validated on Hopper hardware**, and the details the paper leaves out are explicit, tested assumptions.
- **Mitigations, each with a stated cost:**
  - promotion interval (`1/N_C` FP32 adds per MAC);
  - fixed-size partial reductions;
  - Kahan compensation (4 adds per MAC, one extra register);
  - stochastic rounding (16 random bits per rounding);
  - FP32 accumulation.

### Results (software emulation; `SmolLM2-135M`, CPU, FP32, 108 interventions, plus a seeded matmul study)

| Question | Finding |
| :--- | :--- |
| Does 14-bit Hopper-inspired accumulation matter at model level? | Not here. With per-tensor FP8 operands, accumulation error (median `1.35e-4` at `N_C=128`, `7.9e-4` without promotion) is far below quantisation error (`2.46e-2`); logit metrics stay within 0.72% of FP64 accumulation for `N_C <= 256`, with identical flips |
| How large can the accumulation error get? | At K = 4096 without promotion: 0.32% (max-norm) under the default assumptions, **4.9%** with floor truncation and the accumulator inside the alignment. Promotion at `N_C=128` keeps all variants at or below 0.16% |
| Format ranking (median injected error) | BF16 `1.1e-3` < FP8 per-tensor `2.5e-2` < MXFP8 `3.3e-2` < NVFP4 `8.2e-2` < NVFP4 16x16 weights `1.0e-1` < MXFP4 `1.4e-1`; 4-bit formats: 11 greedy flips each, FP8 formats: 2 to 4 |
| Why is MXFP8 worse than per-tensor FP8? | The OCP MX scale rule clamps block maxima in (448, 512) x scale: 0.85% of elements, 22% of the squared error |
| Best BF16 accumulation mitigation | Kahan: 13x lower accumulation error, KL at the most sensitive target `7.4e-2` to `2.8e-4`. 16-element partial reductions: 3.7x. Stochastic rounding: **worse** than RNE at 5 of 6 targets |
| Block size and outliers | Smaller blocks help NVFP4, but not MXFP4/MXFP8 on Gaussian data (more blocks means more clamping); with 100x outlier channels, 4-bit error on the other channels grows from about `0.21` (block 16) to `0.41` (block 64) |

`bf16_bf16acc_seq_rne` through the v0.4 emulator reproduces every v0.2 `bf16in_bf16acc_os_seq` metric exactly (cross-engine check).

Full results: [docs/REPORT_V0_4.md](docs/REPORT_V0_4.md). Sources, choices where the specs are silent, Hopper assumptions, costs and API: [docs/ARITHMETIC_MODELS.md](docs/ARITHMETIC_MODELS.md). Canonical outputs: [model level](results/arithmetic_impact/experiment_20261129T004835Z_27af3df5/report.md), [matmul study](results/arithmetic_study/experiment_20261129T002720Z_202f47d1/report.md).

![Hopper-inspired accumulation error vs promotion interval](results/arithmetic_study/experiment_20261129T002720Z_202f47d1/figures/hopper_accumulation_vs_nc.png)

---

## Batch Invariance and Execution Paths (`v0.3`)

`v0.3` asks whether the *same request* (identical weights, identical token ids, teacher-forced) gets bitwise-identical logits when only its execution context changes, and which operation first produces a difference when it does not. Each context changes one declared dimension: batch size, slot order, padding (side, amount, explicit mask), neighbouring requests at a fixed shape, or chunked KV-cache prefill. Every context is run three times (run-to-run determinism) and every non-equal comparison is traced operation by operation to the first operation whose inputs are bitwise equal but whose output differs. A kernel probe then re-runs the implicated row-wise modules on real activations at different row counts.

### Results (`SmolLM2-135M`, FP32, 8 prompts, 114 contexts, 132 comparisons per backend, Apple M1)

| | CPU (Accelerate) | MPS |
| :--- | :--- | :--- |
| Run-to-run determinism, reference revisit, trace controls | all pass (114/114 contexts) | all pass (114/114 contexts) |
| Batch size 2, 4, 8 (equal length, no padding) | **bitwise invariant** (14/14) | **not invariant** (0/14, max 1.6e-4 logit) |
| Different neighbours or order at a fixed shape (matched) | invariant (20/20) | invariant (20/20) |
| Padding by 1 or 16 tokens (left/right) | not invariant (8/32 equal) | not invariant (14/32 equal) |
| Explicit all-ones mask; full prompt through the KV-cache path | invariant (16/16) | invariant (16/16) |
| Chunked prefill, chunk 1/4/16 | not invariant (0/22) | not invariant (0/22) |
| First source operation (layer 0 in every case) | `attention_core` for padding and chunks; `q_proj` for single-token chunks | `k_proj` for batching (and 4 padding cases); `attention_core` for padding; `q_proj` or `input_layernorm` for chunks |
| Greedy flips | **0/132** (max KL 4.3e-9) | **0/132** (max KL 1.9e-9) |

- **Batch invariance is a backend property here.** Same model, weights, tokens and machine: CPU logits are bitwise identical at every batch size and slot, MPS logits change with batch size. Each MPS context is itself run-to-run deterministic, so this is a batch-dependent numerical difference, not random nondeterminism.
- **Shapes, not neighbours.** Changing other requests' content at a fixed shape never changed a request (40/40 matched comparisons on both backends).
- **The kernel probe confirms the attribution.** On CPU, `nn.Linear` per-row results change only for single-row calls; every 2 to 128 row call is row-invariant. On MPS, `k_proj` (576 to 192) changes at 16 rows and above, which is exactly the batched case.
- **No prediction changed.** The largest deviation (5.6e-4 logit) is 14x below the smallest top-1/top-2 margin in the workload. This is a negative result for this model, FP32 and teacher forcing only.

Full results: [docs/REPORT_V0_3.md](docs/REPORT_V0_3.md). Methodology, padding contract, attribution and API: [docs/BATCH_INVARIANCE.md](docs/BATCH_INVARIANCE.md). Canonical outputs: [CPU](results/batch_invariance/experiment_20261128T234128Z_0e3dd5d7/report.md), [MPS](results/batch_invariance/experiment_20261128T234653Z_8c001952/report.md).

![Per-request logit deviation by execution context (CPU)](results/batch_invariance/experiment_20261128T234128Z_0e3dd5d7/figures/logit_deviation_by_context.png)

---

## Model-Level Numerical Impact (`v0.2`)

`v0.2` connects the simulator to a real model. It replaces the output of **one** linear projection in `HuggingFaceTB/SmolLM2-135M` with a SystolicDrift result, lets the rest of the PyTorch model run unchanged, and measures how the difference reaches the final logits and greedy predictions (teacher-forced, batch size 1).

Every experiment runs three executions and refuses to interpret interventions unless the first two agree:

1. **Baseline**: unmodified model (run twice; must be bitwise run-to-run deterministic).
2. **Control**: hook installed, original projection output replayed through the same host round-trip and restore path; must match the baseline bitwise.
3. **Intervention**: projection output replaced by `SystolicArraySimulator(config).matmul(A, W.T)`, bias added once afterwards.

### Results (`SmolLM2-135M`, CPU, FP32, 4 prompts / 80 positions, 60 interventions)

Layers `0, 15, 29` x `q_proj, v_proj, o_proj, down_proj` x 5 configurations on a `16x16` array, full projection shapes (`K` up to `1536`). Measured on an Apple M1 (8 GB) in `330 s`, peak RSS about `1.1 GB`. Full output: [`results/model_impact/experiment_20261128T150446Z_cd7dfd45/`](results/model_impact/experiment_20261128T150446Z_cd7dfd45/report.md).

- **Validity**: baseline deterministic, 12/12 controls bitwise equal to baseline, hidden states upstream of every intervened layer bitwise unchanged, intervention repeat bitwise equal. A second independent process reproduced every non-timing metric exactly.
- **Injection noise floor**: replacing a projection with its FP64-accumulated result changes it by `3.5e-7` to `6.8e-7` relative L2, the same order as the FP32 backend's own error (`3.4e-7` to `6.8e-7`). Final logits move by at most `1.8e-6` relative L2 (mean KL at most `2.9e-11`).
- **Accumulation dominates input quantisation under BF16 accumulation**: BF16 operand quantisation alone gives `8.3e-4` to `1.8e-3` projection error; BF16 accumulation adds `6.5e-3` to `1.2e-2` (chunked WS) or `1.9e-2` to `4.6e-2` (sequential OS `M-N-K`).
- **Reduction order matters downstream**: with identical BF16 operands and BF16 accumulators, sequential full-`K` reduction has `2.6x` to `5.7x` the projection error of chunked WS and `5.3x` to `35x` its mean logit KL, at `0.80x` the simulated cycles.
- **Sensitivity is concentrated**: all 44 reduced-precision (BF16 or FP8) interventions outside layer-29 `down_proj` produced no greedy flips and mean KL at most `1.2e-3`; their logit/projection error ratio was `0.03` to `0.89`. Layer-29 `down_proj` amplified (ratio `1.6` to `2.8`) and produced all 8 observed flips (mean KL up to `7.4e-2` for BF16/BF16 sequential).
- **Position 0 dominates that effect**: 6 of the 8 flips are at position 0 (no BOS token is added, so it predicts from a single token). For layer-29 `down_proj` BF16/BF16 sequential, mean KL is `1.43` at position 0 and `2.4e-3` elsewhere. The position-0 `down_proj` output norm there is `5.9x` to `7.8x` the median of other positions, and position 0 carries `98%` to `99.9%` of the residual stream's squared norm from layer 11 to layer 27 (measured); a causal link is not established.

These results describe this model, revision, prompt set and backend. A no-flip result elsewhere is a valid negative result for this workload only.

![Projection error vs final-logit impact](results/model_impact/experiment_20261128T150446Z_cd7dfd45/figures/projection_vs_logit_error.png)

Full v0.2 write-up with analysis: [docs/REPORT_V0_2.md](docs/REPORT_V0_2.md). Methodology, metric definitions, supported scope and the Python API: [docs/MODEL_IMPACT.md](docs/MODEL_IMPACT.md). Milestone status: [docs/IMPLEMENTATION_STATUS.md](docs/IMPLEMENTATION_STATUS.md).

---

## Figure Gallery

Every figure below is regenerated from committed canonical results by `uv run python scripts/make_showcase_figures.py`; the v0.1 charts come from `scripts/make_charts.py`. All values are software emulation or measurements on an Apple M1; none is a hardware validation.

### `v0.5` mitigation and cost/accuracy

| | |
| :---: | :---: |
| ![BF16 accumulation Pareto](figures/v05_pareto_bf16_accumulation.png) | ![Weight-format Pareto](figures/v05_pareto_weight_format.png) |
| Accumulator choice and selective FP32 against declared budgets | Weight-only formats: MXFP4 base with selective MXFP8 |
| ![FP8 promotion Pareto](figures/v05_pareto_fp8_promotion.png) | ![Ranking control](figures/v05_ranking_control.png) |
| FP8 operands: the promotion interval does not move model-level KL | Most- vs least-sensitive projections upgraded at equal k |
| ![Selective upgrade curve](figures/v05_selective_upgrade_curve.png) | ![Held-out transfer](figures/v05_holdout_transfer.png) |
| KL against the share of MACs upgraded | Calibration vs held-out KL for every re-validated plan |

![Single-projection sensitivity heatmap](figures/v05_sensitivity_heatmap.png)

### `v0.4` formats and accumulators

| | |
| :---: | :---: |
| ![Format error ladder](figures/v04_format_error_ladder.png) | ![Mitigations at model level](figures/v04_mitigations_model_level.png) |
| ![Hopper promotion interval](figures/v04_hopper_promotion_interval.png) | ![Reduction chunk size](figures/v04_reduction_chunk_size.png) |

![Block size vs outliers](figures/v04_block_size_vs_outliers.png)

### `v0.3` batch invariance

| | |
| :---: | :---: |
| ![Bitwise invariance by dimension](figures/v03_bitwise_invariance_by_dimension.png) | ![Logit deviation by dimension](figures/v03_logit_deviation_by_dimension.png) |

![First source operation](figures/v03_first_source_operation.png)

### `v0.2` model-level impact

| | |
| :---: | :---: |
| ![Injected error vs KL](figures/v02_injected_error_vs_kl.png) | ![Propagation ratio](figures/v02_propagation_ratio.png) |

![Residual propagation](figures/v02_residual_propagation.png)

---

## Baseline Simulator (`v0.1.0`)

**SystolicDrift** is a cycle-stepped 2D systolic array simulator in Python for isolating how **array geometry** (`8x8` vs. `16x16`), **dataflow** (`weight_stationary` vs. `output_stationary`), **tile loop order** (`M-N-K`, `K-M-N`, `K-N-M`), and **accumulator precision** (`FP32`, `FP16`, `BF16`) change floating-point rounding drift on real transformer layers.

Floating-point addition is non-associative. Even when every hardware schedule consumes bit-identical quantized inputs, the dataflow and loop order change the reduction tree along `K`, producing measurable divergence in narrow accumulators alongside distinct cycle and memory-traffic profiles.

---

## Executive Summary of Results (`SmolLM2-135M`, Layer 15)

Evaluated across **144 controlled runs** (`29.34s` total runtime on an Apple M1 Mac, 8 GB RAM) on real activations and weights extracted from `HuggingFaceTB/SmolLM2-135M` (`(M, K, N) = (16, 256, 256)`, `1,048,576` MACs per matmul):

- **Accumulator precision sets the baseline by 4 to 5 orders of magnitude**: Mean relative L2 error rises from `4.00e-8` (`FP32`) to `9.29e-4` (`FP16`) and `7.59e-3` (`BF16`, peaking at `1.94e-2`). Zero `NaN`/`Inf` values occurred across all 144 runs.
- **Dataflow and loop order create a 2.0x to 2.71x drift spread in `BF16` accumulation**: Sequential reduction across all 256 `K` steps in `OS M-N-K` (`os_seq_k`) yields `0.019448` relative L2 drift on `mlp_down_proj`, whereas chunked `WS 16x16` (`ws_chunked_k16`) drops drift to `0.007175` at a `1.32x` cycle cost (`15,872` vs. `12,032` cycles).
- **Loop order changes preload cycles without changing WS numerics**: On an `8x8` weight-stationary array (`M=16` splits into two `8`-row tiles), `K-N-M` reuses each weight tile across `M`, cutting total cycles from `61,440` (`M-N-K`) to `53,248` with identical numerical output (`0.004561` rel L2 on `attn_q_proj`).
- **Peak absolute errors concentrate in the magnitude tail**: `top1p_max_abs` equals the global `max_abs_error` (`0.076238` on `attn_q_proj`, `OS 16x16 M-N-K`, `BF16` acc), matching the heavy-tailed input activation profile (crest factor `20.17`).

Read the full analysis in [REPORT.md](docs/REPORT.md).

---

## Hardware and Numerical Execution Model

To isolate order-dependent rounding from operand quantization, `A` and `B` are quantized **once** per input dtype (`bf16` or `fp8_e4m3`) before sweeping hardware schedules. Every PE multiply and partial-sum addition executes explicit IEEE round-to-nearest-even (RNE) rounding in `acc_dtype`.

| Schedule | Mapping on `(R, C)` Grid | K-Reduction Order | Preload / Drain Overhead |
| :--- | :--- | :--- | :--- |
| `weight_stationary` (`M-N-K`, `K-M-N`) | Weight tile `(K_t <= R, N_t <= C)` fixed in PEs, activations stream East, psums flow South | Chunked (`K_t = R` per tile, `ws_chunked_kR`) | `R` preload cycles on every `(k, n)` miss |
| `weight_stationary` (`K-N-M`) | Same PE execution, outer `(k, n)` keeps weight tile resident across all `M`-tiles | Chunked (`K_t = R` per tile, `ws_chunked_kR`) | `R` preload cycles once per `(k, n)` block |
| `output_stationary` (`M-N-K`) | Output tile `(M_t <= R, N_t <= C)` fixed in PEs across all `K`-tiles | Sequential over full `K` (`os_seq_k`) | `R` drain cycles once per `(m, n)` tile |
| `output_stationary` (`K-M-N`, `K-N-M`) | Output tile resets per `K`-tile and drains to off-array accumulator buffer | Chunked (`K_t = R` per tile, `os_chunked_kR`) | `R` drain cycles on every `(m, n, k)` tile |

---

## Experimental Workloads

Extracted via forward hooks on `model.layers.15` of `HuggingFaceTB/SmolLM2-135M` (`seq_len = 16`, sliced to `K = 256, N = 256`):

| Workload Layer | Shape `(M, K, N)` | Act RMS | Act Max Abs | Crest Factor (`Max / RMS`) | Weight Std | Ref Output RMS | Ref Output Max Abs |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `attn_q_proj` (`self_attn.q_proj`) | `(16, 256, 256)` | `0.3419` | `6.8957` | `20.17` | `0.1846` | `1.0072` | `8.8812` |
| `mlp_down_proj` (`mlp.down_proj`) | `(16, 256, 256)` | `0.1390` | `2.3013` | `16.56` | `0.1816` | `0.3894` | `2.2584` |

---

## Benchmark Results and Metrics

### 1. Drift by Accumulator Precision (All 144 Runs)

Error measured against the quantized-input `FP64` reference (`ref_q = quant(A) @ quant(B)` in `FP64`):

| Accumulator Dtype | Mantissa Bits | Mean Rel L2 Error | Max Rel L2 Error | Relative Drift vs. `FP32` | Non-Finite Count |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `fp32` | `23` (+1 implicit) | `4.00e-8` | `1.49e-7` | `1.0x` | `0` |
| `fp16` | `10` (+1 implicit) | `9.29e-4` | `2.53e-3` | `~23,200x` | `0` |
| `bf16` | `7` (+1 implicit) | `7.59e-3` | `1.94e-2` | `~189,700x` | `0` |

![Numerical drift across accumulator precisions and dataflow schedules](figures/drift_by_precision_and_dataflow.png)

### 2. Representative Schedule Comparison (`BF16` Accumulation)

Selected runs from `results/ablation_details.json` and `results/ablation_summary.csv` showing the accuracy-latency tradeoff:

| Layer | Input | Array | Dataflow & Order | Addition Tag | Rel L2 Error | Top-1% Rel L2 | Max Abs Error | Total Cycles | Wall Time |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `attn_q_proj` | `bf16` | `8x8` | `WS M-N-K` | `ws_chunked_k8` | `0.004561` | `0.003746` | `0.068220` | `61,440` | `0.50s` |
| `attn_q_proj` | `bf16` | `16x16` | `WS K-M-N` / `OS K-N-M` | `chunked_k16` | `0.005641` | `0.005372` | `0.080651` | `15,872` | `0.14s` |
| `attn_q_proj` | `bf16` | `16x16` | `OS M-N-K` | `os_seq_k` | `0.009072` | `0.005784` | `0.076238` | `12,032` | `0.13s` |
| `attn_q_proj` | `bf16` | `8x8` | `OS M-N-K` | `os_seq_k` | `0.009072` | `0.005784` | `0.076238` | `45,568` | `0.49s` |
| `mlp_down_proj` | `bf16` | `16x16` | `WS K-M-N` / `OS K-N-M` | `chunked_k16` | `0.007175` | `0.005865` | `0.025038` | `15,872` | `0.14s` |
| `mlp_down_proj` | `bf16` | `8x8` | `OS M-N-K` | `os_seq_k` | `0.019448` | `0.017391` | `0.058732` | `45,568` | `0.49s` |
| `attn_q_proj` | `fp8_e4m3` | `16x16` | `WS K-M-N` / `OS K-N-M` | `chunked_k16` | `0.005245` | `0.004805` | `0.086342` | `15,872` | `0.14s` |
| `attn_q_proj` | `fp8_e4m3` | `8x8` | `OS M-N-K` | `os_seq_k` | `0.009159` | `0.004951` | `0.076210` | `45,568` | `0.49s` |
| `mlp_down_proj` | `fp8_e4m3` | `16x16` | `WS K-M-N` / `OS K-N-M` | `chunked_k16` | `0.007262` | `0.006795` | `0.023582` | `15,872` | `0.14s` |
| `mlp_down_proj` | `fp8_e4m3` | `8x8` | `OS M-N-K` | `os_seq_k` | `0.018960` | `0.015762` | `0.048489` | `45,568` | `0.49s` |

Full per-run rows (including `cosine_sim`, `rmse`, `top1p_*`, `e2e_*`, `utilization`, `weight_loads`, and `output_drains`) are stored in `results/ablation_summary.csv` and `results/ablation_details.json`.

![Accuracy vs. latency tradeoff across schedules](figures/drift_vs_cycles_pareto.png)

### 3. Tail Outliers and End-to-End Precision Budget

![Tail outlier error and input quantization breakdown](figures/tail_outlier_and_quantization_breakdown.png)

Key engineering takeaways from the plots:

1. **Why `FP16` beats `BF16` here (`9.29e-4` vs `7.59e-3`)**: `FP16` has 3 extra mantissa bits (`10` vs `7`), giving ~8x lower rounding noise when partial sums stay below `65,504` (`SmolLM2-135M` layer-15 max output is `8.88`).
2. **Why `OS M-N-K` drifts up to 2.71x worse**: Continuous `K=256` accumulation in a single PE register accumulates rounding error linearly (`os_seq_k`), while chunked reduction (`k=8` or `k=16`) bounds partial-sum growth and absorption.
3. **Where input quantization vs. accumulation dominates**: Under `FP8 E4M3` inputs, end-to-end error vs. unquantized `FP64` plateaus near `~0.038` for `FP32` and `FP16` accumulators (input quantization dominates). Switching to a `BF16` accumulator adds `0.01896` pure accumulation drift on `mlp_down_proj`.
4. **Pareto winner**: `16x16` `WS` (`15,872` cycles) avoids the `2.0x` to `2.71x` sequential `BF16` drift penalty of `OS 16x16 M-N-K` (`12,032` cycles, `34.04%` PE utilization) for only a `1.32x` cycle increase.

---

## Programmatic Usage

```python
from systolic_drift import (
    SystolicArraySimulator,
    SystolicConfig,
    compute_fp64_reference,
    evaluate_simulation,
    load_workloads,
)

workloads = load_workloads(source="auto", seq_len=16, max_k=256, max_n=256)
wl = workloads["attn_q_proj"]

cfg = SystolicConfig(
    array_rows=16,
    array_cols=16,
    dataflow="weight_stationary",
    loop_order="K-N-M",
    input_dtype="bf16",
    acc_dtype="bf16",
)
result = SystolicArraySimulator(cfg).matmul(wl.activations, wl.weights)
ref = compute_fp64_reference(wl.activations, wl.weights, input_dtype="bf16")
report = evaluate_simulation(result, ref)

print(
    f"rel_l2={report.rel_l2_error:.6f}, top1p_max={report.top1p_max_abs:.6f}, cycles={report.total_cycles}"
)
```

---

## Repository Structure

```text
systolic-drift/
├── README.md                 # Architecture overview, metrics, figures, and quickstart
├── docs/REPORT.md            # v0.1 write-up: matmul-level drift study
├── docs/REPORT_V0_2.md       # v0.2 write-up: model-level numerical impact
├── docs/MODEL_IMPACT.md      # v0.2 methodology, metric definitions, scope and API
├── docs/REPORT_V0_3.md       # v0.3 write-up: batch invariance and execution paths
├── docs/BATCH_INVARIANCE.md  # v0.3 methodology, terminology, padding contract, attribution, API
├── docs/REPORT_V0_4.md       # v0.4 write-up: block-scaled formats and accumulator models
├── docs/ARITHMETIC_MODELS.md # v0.4 sources, spec choices, Hopper assumptions, costs, API
├── docs/REPORT_V0_5.md       # v0.5 write-up: mitigation and cost/accuracy optimisation
├── docs/MITIGATION.md        # v0.5 method: execution plans, families, budgets, cost model, CI
├── docs/REPORT_V1_0.md       # v1.0 write-up: profiling, engine speedups, Rust decision, conformance
├── docs/CONFORMANCE.md       # v1.0 method: execution paths, log-prob metrics, validity gates
├── docs/USAGE.md             # v1.0 CLI, Python API, result directories, layering, support matrix
├── docs/IMPLEMENTATION_STATUS.md  # Verified milestone progress
├── pyproject.toml            # Dependencies (numpy, torch, transformers, pytest, matplotlib)
├── src/systolic_drift/
│   ├── dtypes.py             # IEEE RNE casting & MAC rounding (FP64/FP32/BF16/FP16/FP8)
│   ├── simulator.py          # 2D PE grid (WS & OS): vectorised engine + cycle-stepped reference
│   ├── tiling.py             # Tile slicing, edge padding, and M/N/K traversal schedules
│   ├── tensors.py            # HuggingFace tensor extractor + deterministic synthetic fallback
│   ├── metrics.py            # Cosine sim, rel L2, max abs, top-1% tail error, cycle stats
│   ├── model_metrics.py      # v0.2 analysis: KL, flips, top-k, margins, error budget, propagation
│   ├── intervention.py       # v0.2 runtime: nn.Linear forward hook (control / intervention)
│   ├── runtime.py            # v0.2 runtime: Llama adapter, explicit projection paths, forwards
│   ├── experiment.py         # v0.2 baseline/control/intervention orchestration and manifest
│   ├── reporting.py          # v0.2 result directory, figures and report.md
│   ├── batching.py           # v0.3 runtime: padded batches, chunked KV-cache prefill, kernel probe
│   ├── tracing.py            # v0.3 runtime: read-only per-operation tracer, Llama dataflow graph
│   ├── invariance.py         # v0.3 analysis: bitwise comparison, run-to-run, op attribution
│   ├── batch_invariance.py   # v0.3 contexts, determinism checks, comparisons, manifest
│   ├── batch_reporting.py    # v0.3 result directory, figures and report.md
│   ├── formats.py            # v0.4 Core: E2M1/E8M0, MXFP4/MXFP8, NVFP4, per-tensor FP8
│   ├── accumulators.py       # v0.4 Core: Hopper-inspired, sequential RNE/SR/Kahan/chunked, FP64
│   ├── emulator.py           # v0.4 Core: EmulatorConfig = operand format + accumulator
│   ├── config_sets.py        # v0.4 runtime: named model-level configuration sets
│   ├── arithmetic_study.py   # v0.4 analysis: matmul-level controlled study and artifacts
│   ├── cost.py               # v0.5 Core: analytical cost model (adder bits, state, storage)
│   ├── pareto.py             # v0.5 analysis: Pareto frontier, error budgets, budget selection
│   ├── plans.py              # v0.5 runtime: multi-projection execution plans and evaluation
│   ├── mitigation.py         # v0.5 families, sensitivity ranking, sweeps, held-out validation
│   ├── mitigation_reporting.py  # v0.5 result directory, figures and report.md
│   ├── conformance.py        # v1.0 runtime: execution paths, teacher-forced log-prob conformance
│   ├── conformance_reporting.py  # v1.0 result directory, figures and report.md
│   ├── cli/                  # v1.0 `systolic-drift` command line (one module per command)
│   └── data/prompts/         # Packaged prompt sets: smoke_v0_2.jsonl (4), batch_v0_3.jsonl (8)
├── scripts/
│   ├── run_experiments.py    # Executes 144-run ablation sweep -> CSV/JSON
│   ├── make_charts.py        # Generates comparison charts -> figures/
│   ├── run_model_impact.py   # v0.2 model-level experiment -> results/model_impact/
│   ├── run_batch_invariance.py  # v0.3 batch-invariance experiment -> results/batch_invariance/
│   ├── run_arithmetic_study.py  # v0.4 matmul-level study -> results/arithmetic_study/
│   ├── run_mitigation.py     # v0.5 mitigation experiment -> results/mitigation/
│   ├── benchmark_core.py     # v1.0 offline Core kernel benchmark (both simulator engines)
│   ├── make_showcase_figures.py  # README showcase figures (v0.2 to v0.5) -> figures/
│   └── analyze_position_sensitivity.py  # v0.2 post-hoc position/depth analysis
├── tests/
│   ├── test_simulator.py     # Rounding, single-tile equivalence, edge shapes, cancellation probes
│   ├── test_metrics.py       # Analytical metric checks and non-finite edge cases
│   ├── test_model_metrics.py # Analytical logit/KL/top-k/margin/error-budget checks
│   ├── test_intervention.py  # Hook mechanics on toy modules: bias, shapes, ordering, cleanup
│   ├── test_model_impact.py  # Tiny local Llama integration tests (+ optional SmolLM2 test)
│   ├── test_batching.py      # v0.3 padding, chunked prefill, tracer, planted-source attribution
│   ├── test_invariance.py    # v0.3 analytical analysis checks + simulator row invariance
│   ├── test_batch_invariance.py  # v0.3 experiment on tiny local Llama (+ optional SmolLM2 test)
│   ├── test_formats.py       # v0.4 MX / NVFP4 / E2M1 / E8M0 reference vectors
│   ├── test_accumulators.py  # v0.4 Hopper-inspired analytics, SR, Kahan, emulator equivalences
│   ├── test_arithmetic_impact.py  # v0.4 hook vs direct emulation, tiny-Llama end to end
│   ├── test_arithmetic_study.py   # v0.4 study structure, controls and artifacts
│   ├── test_cost.py          # v0.5 exact cost counts, consistency with the emulator
│   ├── test_pareto.py        # v0.5 frontier, budgets and selection edge cases
│   ├── test_plans.py         # v0.5 plan control, v0.2 equivalence, hook cleanup
│   ├── test_mitigation.py    # v0.5 experiment on tiny local Llama: checks, sweeps, artifacts
│   ├── test_simulator_engines.py  # v1.0 vectorised vs cycle engine: bitwise outputs and counters
│   ├── test_conformance.py   # v1.0 log-prob metrics, paths, tiny-Llama conformance (+ SmolLM2)
│   ├── test_cli.py           # v1.0 CLI: help, simulate, audit, impact, reproduce, diff, shims
│   └── test_architecture.py  # v1.0 layering: Core and Analysis import without torch
├── results/                  # v0.1 ablation, v0.2 model_impact/, v0.3 batch_invariance/, v0.4 arithmetic_impact/ and arithmetic_study/, v0.5 mitigation/ and mitigation_mps/ (MPS calibration), v1.0 conformance/ and benchmarks/
└── figures/                  # Generated PNG charts and README SVG badges
```

---

## Quickstart

### 1. Environment Setup

```bash
uv sync    # Python 3.12 (.python-version), locked dependencies (uv.lock)
```

### 2. Run Unit Tests (offline safe)

507 tests cover the v1.0 bitwise parity of the vectorised and cycle-stepped systolic engines, the CLI end to end on a tiny local checkpoint (including `reproduce` and `diff`), the Core/Analysis layering, log-probability conformance metrics and paths, and IEEE RNE bit-patterns, single-tile WS/OS bitwise equivalence, edge shapes, cancellation probes, dataflow reuse invariants, metric edge cases, the v0.2 hook, analysis and experiment paths, the v0.3 padding contract, chunked prefill, tracer, planted-source attribution and kernel probe on tiny locally constructed models, the v0.4 MX/NVFP4 reference vectors, Hopper-inspired accumulator analytics, stochastic rounding, Kahan and emulator equivalences, the v0.5 analytical cost counts, Pareto and budget selection, execution-plan controls and the mitigation experiment on a tiny local Llama, and the CI comparator and v0.5 selection-consistency gate. Three extra tests load `SmolLM2-135M` and are opt-in:

```bash
uv run pytest
SYSTOLIC_DRIFT_RUN_SLOW=1 uv run pytest -m slow
```

### 3. Command Line

```bash
uv run systolic-drift --help
uv run systolic-drift simulate --input-dtype fp8_e4m3 --acc-dtype bf16 --array-size 16x16   # offline
uv run systolic-drift audit --generate-tokens 16 \
    --candidate decode:prefill=1 --candidate bf16:dtype=bfloat16 --candidate mps:device=mps
uv run systolic-drift reproduce results/model_impact/experiment_20261128T150446Z_cd7dfd45 --diff
uv run python scripts/benchmark_core.py      # Core kernel timings, both engines
```

The canonical v1.0 conformance run (`results/conformance/`) takes about 4 min and 2.2 GB peak RSS on an M1. See [docs/USAGE.md](docs/USAGE.md) for every command, the Python API and the result layout.

### 3b. Run the v0.1 Experiments and Generate Figures

```bash
uv run python scripts/run_experiments.py
uv run python scripts/make_charts.py
```

For completely offline execution without downloading `HuggingFaceTB/SmolLM2-135M`, use `--source synthetic`:

```bash
uv run python scripts/run_experiments.py --source synthetic
uv run python scripts/make_charts.py
```

### 4. Continuous Integration

| Workflow | Job | Runs on | What it guards |
| :--- | :--- | :--- | :--- |
| `ci.yml` (every push and PR) | `lint` | Ubuntu | `ruff check` and `ruff format --check` over the whole repository |
| | `test` | Ubuntu (Python 3.10 to 3.13), macOS 15 arm64 (3.12) | Full offline suite on tiny local models |
| | `package` | Ubuntu | `uv.lock` freshness, sdist/wheel build, clean-venv install and import of every module (including the v1.0 CLI and conformance modules), packaged prompt sets, and CLI smoke tests from the installed wheel: `--version`, every subcommand's `--help`, `python -m systolic_drift`, and an offline `simulate` run on both engines that must agree |
| | `integration` | Ubuntu | Real SmolLM2-135M tests: v0.2 intervention, v0.3 batch-invariance and v1.0 conformance smoke (model cached) |
| `numerical-regression.yml` (main, nightly, manual) | `v01-ablation` | macOS 15 arm64 | Re-runs the 144-run v0.1 ablation and compares it with `results/ablation_summary.csv` |
| | `v02-model-impact` (3 shards) | macOS 15 arm64 | Re-runs all 60 v0.2 interventions at the pinned model revision, requires every validity check to pass, and compares with the committed canonical results |
| | `v03-batch-invariance` | macOS 15 arm64 | Re-runs the v0.3 CPU experiment, requires run-to-run determinism, reference revisit and trace controls, then compares deviation magnitudes (absolute bounds), flips (exact) and the bitwise invariance structure, first source operations and kernel probe (exact, against a runner reference in `results/ci_reference/`; the M1 comparison is reported, not gated) |
| | `v04-arithmetic-impact` (3 shards) | macOS 15 arm64 | Re-runs the 108 v0.4 interventions (18 format and accumulator configurations), requires every validity check, then compares errors, logit impact, flips and operation counts with the committed results; FP64-accumulation rows must have exactly zero accumulation error |
| | `v04-arithmetic-study` | macOS 15 arm64 | Re-runs the seeded matmul-level study and compares all 138 rows (errors near exact, counts and labels exact) |
| | `v10-conformance` | macOS 15 arm64 | Runs `systolic-drift audit` on the seven CPU candidates of the canonical v1.0 run, requires every path to be run-to-run deterministic and the scored token ids to match, then compares structure (exact), FP32-path mismatch (absolute bounds) and reduced-precision and emulated mismatch (ratio bounds) via `scripts/ci/check_conformance.sh` |
| `benchmarks.yml` (weekly, manual; never gates) | `core` | macOS 15 arm64, Ubuntu | Runs `scripts/benchmark_core.py` and uploads measured kernel timings; fails only if the vectorised engine stops matching the cycle-stepped reference bitwise |
| | `v05-mitigation` (3 family shards) | macOS 15 arm64 | Re-runs each v0.5 strategy family over all 210 projections, requires every validity check, then compares plan structure and analytical cost (exact; ranked plans must follow the run's own sensitivity ranking), budget selections and held-out verdicts (exact), and whole-model accuracy and sensitivity profiles (calibrated ratio bounds). Wall-clock time is uploaded, never gated |

These jobs check that the software reproduces its own committed results; none of them validates hardware behaviour. **Runner calibration (2026-11-29).** The first GitHub runs (macos-15-arm64, macOS 15.8.2) failed v0.1, v0.3 and v0.5 gates that had been calibrated only on the M1 and its MPS backend. Two runner runs were bitwise identical to each other, so the differences are platform numerics, not nondeterminism or regressions. Headline results held on the runner: v0.3 validity and magnitudes, v0.5 budget selections and held-out verdicts. Three gates were re-derived from the runner data. (1) The v0.3 bitwise structure (32/132 outcomes differ from the M1) is gated against a committed runner reference. (2) v0.5 ranked plans swap one near-tied unit at the k boundary in 3 plans; they are checked for consistency with the run's own ranking (`scripts/ci/check_plan_selection.py`). (3) v0.1 narrow-accumulator and v0.5 sensitivity bounds were widened to 3x to 5x the measured runner shift, and the v0.5 noise-floor plan's ratio floor was raised to FP32 rounding level. The per-gate numbers are in the workflow comments. v1.0 conformance tolerances: a second process and a `--threads 1` run reproduced every CPU row bitwise, so cross-runner tolerances come from the canonical run's MPS paths (FP32 paths: absolute bounds about 10x their magnitude; BF16 and emulated paths: ratio bounds about 5x the CPU-versus-MPS deviation); the gate fails on a planted 1.5x KL change. The vectorised engine was checked by re-running every canonical experiment at zero tolerance (all identical), so the v0.1 to v0.5 jobs are unchanged. v0.5 was calibrated with a second CPU process run as the three CI shards (every non-wall-clock cell identical) and an MPS run. MPS left costs, plan memberships, all budget selections and single-projection flip counts unchanged, but moved whole-model plan KL by up to 1.41x: with every projection rounding activations to BF16, tiny input differences flip rounding decisions and cascade. Its accuracy gates therefore use symmetric ratio bounds (`--ratio`, bounded below as well as above) at 5x to 10x the observed deviation. v0.4 tolerances were calibrated with a second CPU process (bitwise identical for the model run and the study) and an MPS run of the same 108 interventions (at most `8.9e-4` relative drift for projection errors, `1.03e-2` for logit rel L2, `2.3e-2` for mean KL; flips and operation counts unchanged); CI keeps about a 5x margin. v0.3 tolerances were calibrated the same way: a second process and a 1-thread run reproduced every logit digest exactly, and the MPS run bounded magnitude drift (`3.2e-4` logit, `3.2e-9` KL; CI uses about 10x). The bitwise structure step is exact and depends on the runner's BLAS/SDPA kernels; it is gated against `results/ci_reference/macos-15-arm64/batch_invariance/` (see its `PROVENANCE.md` for when to regenerate it). v0.2 regression tolerances were calibrated by comparing a CPU run with an MPS run of the same interventions (a different FP32 backend): observed drift was at most `8.9e-4` relative for projection metrics and `7e-3` for logit metrics, with identical flip counts and simulated cycles. CI uses 5x to 10x that margin; FP32-rounding-level metrics use absolute bounds. The comparator is `scripts/ci/compare_results.py` (tested in `tests/test_ci_compare.py`). Every uv command in CI runs with `UV_LOCKED=1`. Linux installs use CPU-only torch wheels (`[tool.uv.sources]` in `pyproject.toml`).

### 5. Run the v0.2 Model-Level Experiment

Needs `HuggingFaceTB/SmolLM2-135M` (downloaded on first use, about 270 MB). Default: 60 interventions, about 5.5 min and 1.1 GB peak RAM on an M1:

```bash
uv run python scripts/run_model_impact.py
uv run python scripts/run_model_impact.py --layers 29 --projections down_proj --configs bf16in_bf16acc_ws,bf16in_bf16acc_os_seq
uv run python scripts/run_model_impact.py --help
```

### 6. Run the v0.3 Batch-Invariance Experiment

Needs `HuggingFaceTB/SmolLM2-135M`. Default: 8 prompts, 114 contexts, about 72 s and 1.4 GB peak RSS on an M1 CPU (MPS: about 150 s, 1.9 GB peak footprint):

```bash
uv run python scripts/run_batch_invariance.py
uv run python scripts/run_batch_invariance.py --device mps
uv run python scripts/run_batch_invariance.py --help
```

### 7. Run the v0.4 Arithmetic Experiments

The matmul-level study is NumPy only and runs offline (138 rows, about 1.5 s). The model-level run needs `HuggingFaceTB/SmolLM2-135M`; the full v0.4 set is 108 interventions, about 4.5 min and 1.2 to 1.5 GB peak RSS on an M1 CPU:

```bash
uv run python scripts/run_arithmetic_study.py
uv run python scripts/run_model_impact.py --config-set v0.4 --projections q_proj,down_proj \
    --max-interventions 108 --output-root results/arithmetic_impact
uv run python scripts/run_model_impact.py --config-set v0.4-accumulation --layers 29 \
    --projections down_proj --output-root results/arithmetic_impact
```

`--config-set` is one of `v0.2` (default, unchanged), `v0.4-accumulation`, `v0.4-formats`, `v0.4-mitigation` or `v0.4`; `--configs` selects a subset of the chosen set.

### 8. Run the v0.5 Mitigation Experiment

Needs `HuggingFaceTB/SmolLM2-135M`. The canonical run (all 3 families, all 210 projections) takes about 43 min and 1.8 GB peak RSS on an M1 CPU; one family takes 8.5 (FP8) to 17.5 min (BF16, weight formats):

```bash
uv run python scripts/run_mitigation.py --revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2
uv run python scripts/run_mitigation.py --families weight-format
uv run python scripts/run_mitigation.py --families bf16-accumulation --layers 0,29   # PARTIAL coverage, fast
uv run python scripts/run_mitigation.py --budget tight:1e-5:0 --budget relaxed:5e-2:0.1
uv run python scripts/make_showcase_figures.py   # regenerate figures/ from committed results
```
