# Findings: arithmetic formats and accumulators

Canonical results:

| Level | Directory | Size |
| --- | --- | --- |
| Model | `results/arithmetic_impact/experiment_20261203T214409Z_5a015712` | 108 interventions: layers 0, 15, 29 x `q_proj`, `down_proj` x 18 configurations; 4 prompts, 80 positions |
| Matmul | `results/arithmetic_study/experiment_20261203T214414Z_202f47d1` | 138 rows, seed 0 |

Method and sources: [methods/arithmetic-formats.md](../methods/arithmetic-formats.md).

Everything here is software emulation on an Apple M1 CPU. "Hopper-inspired" means the DeepSeek-V3 description plus labelled assumptions. It is not a model of a specific GPU. Operation counts are analytical.

## Summary

1. **At model level, FP8 operand quantisation dwarfs Hopper-inspired accumulation error.**
   - With per-tensor FP8 operands, the median accumulation error is 1.35e-4 at `N_C = 128` and 7.9e-4 with no promotion. Median quantisation error is 2.46e-2.
   - For `N_C` in {16 ... 256}, logit metrics stay within 0.72% of FP64 accumulation (within 4.0% with no promotion), with identical flips (2).
2. **Whether no-promotion error reaches DeepSeek-V3's "nearly 2%" depends on unstated details.**
   - At K = 4096 with no promotion, the max-norm error is 0.32% under the defaults. With floor truncation and the accumulator inside the alignment, it is 4.9%.
   - Promotion at `N_C = 128` brings every variant to 0.16% or less.
3. **Format ranking**, by median injected error with FP64 accumulation:

   | Format | Error |
   | --- | ---: |
   | BF16 | 1.1e-3 |
   | FP8 E4M3, per-tensor or unscaled | 2.5e-2 |
   | MXFP8 E4M3 | 3.3e-2 |
   | NVFP4 (1D) | 8.2e-2 |
   | NVFP4 (16x16 weight blocks) | 1.0e-1 |
   | MXFP4 | 1.4e-1 |

   The 4-bit formats caused 11 flips each over 6 x 80 positions, and the FP8 formats 2 to 4.
4. **MXFP8 is worse than per-tensor FP8 because of the OCP MX scale rule.** Rule 6.3 clamps block maxima in (448, 512) x scale. In the study that is 0.85% of elements, carrying 22% of the squared error.

   An ad hoc diagnostic tried a power-of-two scale that never clamps. It gave 2.69e-2, close to per-tensor FP8 (2.63e-2), while MXFP8 gives 3.01e-2. The diagnostic was run once and is not in the committed artifacts.
5. **Kahan is the most effective BF16 accumulation mitigation measured.**
   - It cuts median accumulation error 13x (3.1e-2 to 2.3e-3), and mean KL at the most sensitive target from 7.4e-2 to 2.8e-4. It costs 4 adds per MAC and one extra register.
   - 16-element partial reductions give 3.7x.
   - Stochastic rounding was worse than RNE at 5 of 6 targets, with 6 flips vs 2.
6. **Smaller blocks help NVFP4, but not MX, on Gaussian data.** For MX, the clamped share doubles each time the block size halves (MXFP4: 0.5%, 2.2% and 4.5% at blocks 64, 32 and 16), which cancels the finer scaling. With 100x outlier channels, 4-bit error on the other channels grows with block size. MXFP8 shows no such growth.

## Matmul study

Activations are `(16, K)` standard normal. Weights are `(K, 64)` with std 0.05.

### Hopper-inspired accumulation

These use per-tensor FP8 operands (quantisation 3.6e-2 to 3.9e-2) and the default assumptions. Values are relative L2 accumulation error.

| K | N_C = 16 | 32 | 64 | 128 | 256 | none |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 3.8e-5 | 4.9e-5 | 6.3e-5 | 9.9e-5 | 1.9e-4 | 1.9e-4 |
| 1024 | 4.0e-5 | 5.1e-5 | 6.7e-5 | 1.0e-4 | 1.9e-4 | 7.7e-4 |
| 4096 | 3.8e-5 | 4.7e-5 | 6.3e-5 | 1.0e-4 | 1.8e-4 | 3.1e-3 |

With promotion, error depends on `N_C` and not on K. Without it, error grows with K. The cost is `1 / N_C` FP32 adds per MAC.

The unstated details, at K = 4096 (relative L2 / max-norm relative):

| Truncation | Accumulator in alignment | N_C = 128 | No promotion |
| --- | --- | --- | --- |
| toward zero (default) | no (default) | 1.0e-4 / 1.2e-4 | 3.1e-3 / 3.2e-3 |
| toward zero | yes | 1.2e-4 / 1.4e-4 | 1.4e-3 / 3.5e-3 |
| floor | no | 7.3e-4 / 3.1e-4 | 3.5e-3 / 3.3e-3 |
| floor | yes | 1.6e-3 / 8.3e-4 | 3.9e-2 / 4.9e-2 |

Floor truncation is biased, so its error accumulates systematically. The paper does not define its "maximum relative error" metric, so only the order of magnitude is comparable.

![Hopper-inspired accumulation error vs promotion interval](../../figures/v04_hopper_promotion_interval.png)

### Block scaling and outliers

K = 1024 with FP64 accumulation, so all of this error is quantisation. Outlier channels 5, 300, 301 and 777 are scaled.

| Factor | BF16 | FP8 per-tensor | MXFP8 E4M3 (32) | NVFP4 (16) | MXFP4 (32) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1x | 2.4e-3 | 3.7e-2 | 4.5e-2 | 1.36e-1 | 1.68e-1 |
| 10x | 2.3e-3 | 3.7e-2 | 4.7e-2 | 1.39e-1 | 1.85e-1 |
| 100x | 2.4e-3 | 3.3e-2 | 3.7e-2 | 1.16e-1 | 1.78e-1 |

Error on the non-outlier channels at 100x outliers:

| Format | Block 16 | 32 | 64 |
| --- | ---: | ---: | ---: |
| MXFP4 | 2.23e-1 | 2.95e-1 | 4.10e-1 |
| NVFP4 | 2.10e-1 | 2.88e-1 | 4.05e-1 |
| MXFP8 E4M3 | 3.2e-2 | 3.0e-2 | 2.8e-2 |

MXFP4 and NVFP4 share the E2M1 element and differ only in the scale. At 1x, NVFP4 is lower by:
- 21% at block 16 (1.36e-1 vs 1.73e-1);
- 12% at 32;
- 10% at 64.

Its clamp share is also smaller (3.4% vs 4.5% at 16). Block sizes other than 32 (MX) and 16 (NVFP4) are research variants.

![4-bit block error vs block size with outlier channels](../../figures/v04_block_size_vs_outliers.png)

### Reduction structure

K = 1024, BF16 accumulation of the same quantised operands, 1x outliers.

| Operands | Chunk 8 | 16 | 32 | 64 | 128 | Full K | Kahan | SR (3 seeds) | FP32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 1.4e-2 | 1.1e-2 | 9.7e-3 | 1.1e-2 | 1.4e-2 | 3.5e-2 | 2.8e-3 | 5.1e-2 to 5.2e-2 | 2.4e-7 |
| MXFP8 E4M3 | 1.4e-2 | 1.1e-2 | 9.5e-3 | 1.1e-2 | 1.4e-2 | 3.8e-2 | 2.3e-3 | 4.9e-2 to 5.1e-2 | 4.4e-8 |
| MXFP4 | 1.4e-2 | 9.7e-3 | 7.3e-3 | 6.4e-3 | 8.0e-3 | 3.1e-2 | 1.8e-3 | 3.4e-2 to 3.6e-2 | 0 |

- **Chunk size:** the best chunk is near `sqrt(K) = 32`. Nothing stands out at the 32-element MX block boundary beyond that trend.
- **FP32 on MXFP4:** measured exactly 0, because every partial sum fit FP32's significand. That is true of this workload, not guaranteed in general.
- **Stochastic rounding:** worse than RNE for every format and seed. It is unbiased but has higher variance, so it mainly helps where RNE stagnates, and that was not the dominant effect here.

![BF16 accumulation error vs partial-reduction chunk size](../../figures/v04_reduction_chunk_size.png)

## Model level

**Setup.**
- **Model and backend:** SmolLM2-135M on CPU, FP32 backend.
- **Prompts:** the 4 `smoke_v0_2` prompts.
- **Interventions:** 108 with 0 skipped. One projection is replaced per intervention.
- **Validity:** all checks passed.
- **Cost:** 259 s originally (75 s with v1.0) and 1.32 GB peak RSS. Four runs took 254 to 268 s, with 1.20 to 1.47 GB peak.

Medians over the six targets:

| Configuration | Injected | Accumulation | Quantisation | Mean KL (median) | Mean KL (max) | Flips |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `fp8t_fp64acc` | 2.46e-2 | 0 | 2.46e-2 | 4.78e-5 | 9.21e-3 | 2 |
| `fp8t_hopper_nc16` | 2.46e-2 | 6.6e-5 | 2.46e-2 | 4.79e-5 | 9.21e-3 | 2 |
| `fp8t_hopper_nc128` | 2.46e-2 | 1.35e-4 | 2.46e-2 | 4.79e-5 | 9.19e-3 | 2 |
| `fp8t_hopper_nc256` | 2.46e-2 | 2.00e-4 | 2.46e-2 | 4.79e-5 | 9.18e-3 | 2 |
| `fp8t_hopper_ncinf` | 2.47e-2 | 7.89e-4 | 2.46e-2 | 4.84e-5 | 9.17e-3 | 2 |
| `bf16_fp64acc` | 1.09e-3 | 0 | 1.09e-3 | 9.0e-8 | 1.07e-5 | 0 |
| `fp8e4m3_fp64acc` (unscaled) | 2.47e-2 | 0 | 2.47e-2 | 7.48e-5 | 1.66e-2 | 4 |
| `mxfp8e4m3_fp64acc` | 3.25e-2 | 0 | 3.25e-2 | 1.36e-4 | 1.23e-2 | 4 |
| `nvfp4_fp64acc` | 8.15e-2 | 0 | 8.15e-2 | 6.62e-4 | 1.27e-1 | 11 |
| `nvfp4w2d_fp64acc` | 1.02e-1 | 0 | 1.02e-1 | 6.28e-4 | 2.44e-1 | 11 |
| `mxfp4_fp64acc` | 1.43e-1 | 0 | 1.43e-1 | 1.67e-3 | 1.70e-1 | 11 |
| `bf16_bf16acc_seq_rne` | 3.10e-2 | 3.10e-2 | 1.09e-3 | 5.79e-5 | 7.40e-2 | 2 |
| `bf16_bf16acc_seq_sr` | 3.76e-2 | 3.76e-2 | 1.09e-3 | 1.07e-4 | 7.28e-2 | 6 |
| `bf16_bf16acc_chunk16_rne` | 8.45e-3 | 8.39e-3 | 1.09e-3 | 4.84e-6 | 2.13e-3 | 2 |
| `bf16_bf16acc_seq_kahan` | 2.54e-3 | 2.32e-3 | 1.09e-3 | 3.6e-7 | 2.79e-4 | 1 |
| `bf16_fp32acc_seq_rne` | 1.09e-3 | 3.5e-7 | 1.09e-3 | 9.0e-8 | 1.07e-5 | 0 |

- **Layer-29 `down_proj` is again the most sensitive target.** It has propagation ratios of 1.0 to 3.6, and most flips: 10 for NVFP4 2D, 7 for MXFP4, 6 for NVFP4 1D. Other targets attenuate (0.03 to 0.89).
- **NVFP4 vs MXFP4.** NVFP4 has lower injected error at every target. 16x16 weight blocks cost 1.16x to 1.36x the error of 1x16 blocks.
- **Hopper-inspired accumulation.** `N_C = inf` moves layer-29 `down_proj` logit rel L2 from 4.20e-2 to 4.36e-2, with flips unchanged. At K = 576 and 1536, quantisation dominates.
- **Engine cross-check.** `bf16_bf16acc_seq_rne` (sequential accumulator) reproduces every metric of the systolic `bf16in_bf16acc_os_seq` exactly at all six shared targets.
- **Separation check.** Every FP64-accumulation configuration has accumulation error exactly 0, and injected error equal to quantisation error.

![Operand-format error ladder at model level](../../figures/v04_format_error_ladder.png)

![BF16 accumulation mitigations at model level](../../figures/v04_mitigations_model_level.png)

![Hopper-inspired accumulation error vs promotion interval](../../results/arithmetic_study/experiment_20261203T214414Z_202f47d1/figures/hopper_accumulation_vs_nc.png)

## Limits

- No hardware validation. The Hopper-inspired assumptions change its no-promotion error by an order of magnitude.
- One 135M model, four prompts, six targets, one projection replaced at a time.
- The study uses Gaussian data.

## Reproduce

```bash
uv run systolic-drift reproduce results/arithmetic_impact/experiment_20261203T214409Z_5a015712 --diff
uv run systolic-drift study --output-root out/study    # study.csv is byte-identical on repeat
```
