# Findings: selective precision

Canonical result: `results/mitigation/experiment_20261129T081501Z_cbab3aae`. Method, cost model and budgets: [methods/selective-precision.md](../methods/selective-precision.md).

Every plan replaces all 210 decoder projections of SmolLM2-135M at once. Everything is software emulation on an Apple M1 CPU. Cost is analytical (adder bits, state bits, weight storage bits), not cycles, energy or area. Selections are the cheapest plan among those evaluated, not a global optimum.

| Item | Value |
| --- | --- |
| Model | SmolLM2-135M @ `93efa2f0`, FP32, SDPA, 4 threads, deterministic |
| Scope | 210 of 210 decoder projections. Attention products, norms, embeddings and LM head native |
| Calibration | `smoke_v0_2`: 4 prompts, 80 positions |
| Held-out | `batch_v0_3` minus the 4 shared ids: 4 prompts, 81 positions |
| Plans | 41 calibration plans (including the noise floor), 23 held-out re-runs, 840 single-projection profiles |
| Validity | Baseline determinism, all-210-hooks control, plan repeatability, upstream states: all pass. 0 plans skipped |
| Noise floor | Mean KL 8.96e-11 (calibration), 1.02e-10 (held-out) |
| Run | 42.5 min originally (32 min with v1.0), 1.83 GB peak RSS, no swap |

Budgets declared before the run: `loose` KL <= 1e-2 and flips <= 5%; `moderate` 1e-3 and 2.5%; `strict` 1e-4 and 0.

## Summary

1. **The loose budget costs 36% of the FP32 adder bits.** The selected plan is BF16 accumulation in 16-element chunks, with FP32 accumulation only in `L9.down_proj` and `L29.down_proj` (1.7% of MACs):
   - 8.76 adder bits per MAC, against 24 for uniform FP32;
   - KL 5.5e-3 and 1 of 80 flips on calibration;
   - KL 8.3e-3 and 4 of 81 flips (4.9%) on held-out, just under the 5% limit.
2. **The moderate budget needs uniform FP32 accumulation** (KL 1.9e-4, 0 flips). The best cheaper plan, chunked BF16 with FP32 on the top 32, reached 1.15e-3 on calibration.
3. **The strict budget is unreachable with BF16 operands.** Even FP64 accumulation gives KL 4.0e-4, so the floor is operand rounding. FP32 and FP64 accumulation (1.9e-4 vs 4.0e-4) are indistinguishable at this sample size.
4. **Kahan is dominated.** It costs 32 adder bits per MAC and reaches KL 2.0e-3, worse than FP32 at 24 bits, and it also holds 32 state bits.
5. **The sensitivity ranking matters.** At equal k, upgrading the most sensitive projections beats the least sensitive by 1.5x to 36x in KL:

   | Family | k | Most sensitive | Least sensitive |
   | --- | ---: | ---: | ---: |
   | BF16 | 4 | 5.6e-2 | 1.9e-1 |
   | BF16 | 64 | 4.4e-3 | 1.6e-1 |
   | MXFP4 weights | 4 | 6.3e-1 | 9.3e-1 |
   | MXFP4 weights | 64 | 2.8e-1 | 9.0e-1 |

   Upgrading the 64 least sensitive BF16 projections (13.8% of MACs) changes KL by under 10%.
6. **Sensitivity sits in the MLP.**
   - `down_proj` carries 56% to 71% of the summed single-projection KL, and the attention projections 2.6% to 6.7%.
   - Ten projections carry 84% to 92%.
   - The most sensitive projection depends on the configuration: `L29.down_proj` for BF16 sequential, `L9.down_proj` for chunked BF16, `L11.down_proj` for FP8 and `L29.up_proj` for MXFP4.
7. **For FP8 operands the promotion interval does not matter at model level.**
   - Every accumulator, FP64 included, gives KL 7.7e-2 to 9.0e-2 and 7 to 10 flips.
   - Accumulation error (4.2e-4 with no promotion) is about 75x below quantisation error (3.2e-2).
   - No FP8 plan meets any budget.
8. **4-bit weight-only quantisation of every projection breaks this model.**

   | Weights | KL | Flips |
   | --- | ---: | ---: |
   | MXFP4 | 0.95 | 25/80 |
   | NVFP4 | 0.53 | 14/80 |
   | MXFP8 | 0.19 | 10/80 |
   | MXFP8 on the top 64 (5.87 bits) | 0.28 | |

   Only BF16 weights meet a budget.
9. **Selections transfer.** All 23 held-out re-runs land within 0.56x to 1.5x of their calibration KL, and every selection still meets its budget. Flip counts move more (MXFP4: 25 to 30).
10. **Single-projection sensitivities are roughly additive**, which is why the ranking works as a first-order heuristic:
    - BF16 sequential: summed single-projection KL 0.163 vs whole-model 0.176;
    - chunked BF16: 1.24e-2 vs 1.92e-2.

    It is not monotone at small k: FP32 on the top 2 BF16-sequential projections gave 0.217, worse than the top 1 (0.127).

![Single-projection sensitivity heatmap](../../figures/v05_sensitivity_heatmap.png)

![Accuracy vs share of the model upgraded](../../figures/v05_selective_upgrade_curve.png)

## BF16 operands

| Plan (calibration) | Adder bits/MAC | State bits/output | KL | Flips | Held-out KL | Held-out flips |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| uniform BF16 sequential | 8.00 | 16 | 1.76e-1 | 10/80 | 1.63e-1 | 10/81 |
| uniform BF16 chunk-16 | 8.50 | 32 | 1.92e-2 | 4/80 | 1.30e-2 | 4/81 |
| chunk-16 + FP32 top 2 (**loose**) | 8.76 | 32 | 5.51e-3 | 1/80 | 8.26e-3 | 4/81 |
| chunk-16 + FP32 top 8 | 9.53 | 32 | 2.56e-3 | 1/80 | 3.73e-3 | 2/81 |
| chunk-16 + FP32 top 32 | 12.17 | 32 | 1.15e-3 | 0/80 | 8.75e-4 | 2/81 |
| sequential + FP32 top 128 | 20.33 | 27.7 | 1.36e-3 | 0/80 | | |
| uniform FP32 (**moderate**) | 24.00 | 32 | 1.89e-4 | 0/80 | 2.21e-4 | 0/81 |
| uniform BF16 + Kahan | 32.00 | 32 | 1.99e-3 | 1/80 | | |
| uniform FP64 (operand floor) | 53.00 | 64 | 4.00e-4 | 0/80 | | |

The cost axis decides the answer:
- **Adder bits:** the chunked base dominates.
- **Accumulator state bits:** chunked BF16 holds two BF16 registers (32 bits, the same as FP32), so the frontier is instead the sequential base with a growing FP32 subset.

The tool reports both axes and cannot choose between them. "chunk-16 + FP32 top 32" met the moderate KL on held-out but not on calibration, so it was not selected: selection never uses held-out data.

![BF16 Pareto frontier](../../figures/v05_pareto_bf16_accumulation.png)

![Ranking control](../../figures/v05_ranking_control.png)

## FP8 operands

| Plan | Adder bits/MAC | FP32 adds/MAC | Accum err (median) | Quant err (median) | KL | Flips |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| N_C = inf | 14.04 | 0.0013 | 4.2e-4 | 3.2e-2 | 8.31e-2 | 9/80 |
| N_C = 128 | 14.20 | 0.0083 | 1.1e-4 | 3.2e-2 | 9.04e-2 | 9/80 |
| N_C = 32 | 14.75 | 0.031 | 7.3e-5 | 3.2e-2 | 7.76e-2 | 10/80 |
| FP64 accumulation | 53.00 | 0 | 0 | 3.2e-2 | 7.66e-2 | 7/80 |
| N_C = inf + N_C=128 on top 4, 16, 64 | 14.04 to 14.11 | | | | 7.8e-2 to 9.0e-2 | 8 to 9 |

KL is not monotone in N_C, and held-out reorders the plans: accumulation differences sit below the operand noise.

![FP8 promotion-interval Pareto frontier](../../figures/v05_pareto_fp8_promotion.png)

## Weight-only formats

| Plan | Weight bits/param | KL | Flips | Held-out KL | Held-out flips |
| --- | ---: | ---: | ---: | ---: | ---: |
| MXFP4 | 4.25 | 9.51e-1 | 25/80 | 9.50e-1 | 30/81 |
| MXFP4 + MXFP8 top 8 | 4.52 | 4.86e-1 | 23/80 | 5.72e-1 | 29/81 |
| NVFP4 | 4.50 | 5.31e-1 | 14/80 | 5.78e-1 | 21/81 |
| MXFP4 + MXFP8 top 16 | 4.76 | 3.42e-1 | 20/80 | 3.71e-1 | 16/81 |
| MXFP4 + MXFP8 top 64 | 5.87 | 2.77e-1 | 11/80 | 2.84e-1 | 16/81 |
| MXFP8 E4M3 | 8.25 | 1.86e-1 | 10/80 | 2.38e-1 | 8/81 |
| BF16 (**loose**, **moderate**) | 16.00 | 4.00e-4 | 0/80 | 2.25e-4 | 1/81 |

These are round-to-nearest quantisers with no calibration, GPTQ/AWQ correction or outlier handling, on a 135M model. They say nothing about larger models or quantisation-aware methods. As a consistency check, `a16_wbf16_fp64acc` reproduces `bf16_fp64acc` from the BF16 family exactly (KL 4.002e-4).

![Weight-format Pareto frontier](../../figures/v05_pareto_weight_format.png)

## Selections and held-out outcome

| Family | Budget | Selected | Cost | KL calibration | KL held-out | Held-out meets budget |
| --- | --- | --- | ---: | ---: | ---: | --- |
| bf16-accumulation | loose | chunk-16 + FP32 top 2 | 8.76 | 5.51e-3 | 8.26e-3 | yes (flip rate 4.94% vs 5%) |
| bf16-accumulation | moderate | uniform FP32 | 24.0 | 1.89e-4 | 2.21e-4 | yes |
| bf16-accumulation | strict | none | | | | |
| fp8-promotion | all | none | | | | |
| weight-format | loose, moderate | BF16 weights | 16.0 | 4.00e-4 | 2.25e-4 | yes |
| weight-format | strict | none | | | | |

![Held-out transfer](../../figures/v05_holdout_transfer.png)

## Limits

- Four calibration and four held-out prompts. The loose selection passes held-out by one flip, and a larger set could reverse it.
- The search covers a designed set of 40 plans. Ranking is single-projection.
- Cost is a first-order proxy with no hardware validation.
- One model, FP32 baseline, CPU, teacher-forced next-token logits.

The MPS run of the same experiment, used to calibrate CI, is kept in `results/mitigation_mps/experiment_20261129T094344Z_d759bd13`. Its tolerances are in `scripts/ci/gates/selective_precision.sh`.

## Reproduce

```bash
uv run systolic-drift reproduce results/mitigation/experiment_20261129T081501Z_cbab3aae --diff -- --no-figures
```
