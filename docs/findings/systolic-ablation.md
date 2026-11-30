# Findings: systolic array ablation

Canonical result: `results/ablation_summary.csv`, `results/ablation_details.json`. Method: [methods/systolic-ablation.md](../methods/systolic-ablation.md).

**Setup.**
- **Workload:** SmolLM2-135M layer 15, `attn_q_proj` and `mlp_down_proj`, `(M, K, N) = (16, 256, 256)`.
- **Runs:** 144, on an Apple M1 (8 GB) with Python 3.12.15.
- **Error references:** the FP64 product of the quantised operands, unless stated.

| Workload | Act RMS | Act max abs | Crest factor | Weight std | Ref output RMS | Ref output max abs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `attn_q_proj` | 0.3419 | 6.8957 | 20.17 | 0.1846 | 1.0072 | 8.8812 |
| `mlp_down_proj` | 0.1390 | 2.3013 | 16.56 | 0.1816 | 0.3894 | 2.2584 |

## Summary

1. **Accumulator precision sets the error level by 4 to 5 orders of magnitude.** No run produced a NaN or Inf: partial sums stay far below the FP16 limit of 65,504, with a maximum output of 8.88.

   | Accumulator | Mean rel L2 | Max rel L2 | vs FP32 |
   | --- | ---: | ---: | ---: |
   | `fp32` | 4.00e-8 | 1.49e-7 | 1x |
   | `fp16` | 9.29e-4 | 2.53e-3 | about 23,200x |
   | `bf16` | 7.59e-3 | 1.94e-2 | about 189,700x |

   FP16 beats BF16 here because it has 3 more significand bits and these values never approach its range limit.

2. **Under BF16 accumulation, reduction order spreads the error 2.0x to 2.7x.**
   - On `mlp_down_proj`, sequential full-K output-stationary (`os_seq_k`) reaches rel L2 0.01945. Chunked 16x16 weight-stationary reaches 0.00718.
   - On `attn_q_proj`, the same schedules give 0.00907 and 0.00564, and 8x8 chunked gives 0.00456.

   A single 256-step register chain accumulates rounding error. Chunks of 8 or 16 bound it.

3. **The fastest schedule is the least accurate.**
   - `OS 16x16 M-N-K` finishes in 12,032 cycles (11,776 wavefront plus 256 drain, 34.0% PE utilisation).
   - `WS 16x16` costs 15,872 cycles (1.32x) and cuts BF16 error by 2.0x to 2.7x.

4. **Loop order changes cycles without changing weight-stationary numerics.** On 8x8, M = 16 is two M tiles, so `K-N-M` reuses each weight tile across both:
   - weight loads drop from 2,048 to 1,024;
   - cycles drop from 61,440 to 53,248;
   - error stays the same (0.004561 on `attn_q_proj`).

   On 16x16, M fits one tile and all three loop orders give identical cycles.

5. **The largest absolute errors sit in the magnitude tail.** For `attn_q_proj` on `OS 16x16 M-N-K` with BF16 accumulation, `top1p_max_abs = 0.07624` equals the global max abs error, while `top1p_rel_l2` (0.00578) stays below the overall 0.00907.

6. **The dominant error source depends on the operand format** (`mlp_down_proj`, `OS 8x8 M-N-K`, end-to-end error):

   | Operands and accumulator | Accumulation error | End-to-end |
   | --- | ---: | ---: |
   | BF16 operands, FP32 accumulator | about 1.5e-7 | about 1.8e-3 (all quantisation) |
   | BF16 operands, BF16 accumulator | 0.01945 | about 0.0195 (accumulation dominates) |
   | FP8 E4M3 operands, FP32 or FP16 accumulator | small | about 0.038 (quantisation dominates) |
   | FP8 E4M3 operands, BF16 accumulator | 0.01896 | adds to the quantisation error |

## Selected BF16-accumulation runs

| Layer | Input | Array | Dataflow and order | Addition | Rel L2 | Top-1% rel L2 | Max abs | Cycles |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| `attn_q_proj` | bf16 | 8x8 | WS M-N-K | `ws_chunked_k8` | 0.004561 | 0.003746 | 0.068220 | 61,440 |
| `attn_q_proj` | bf16 | 16x16 | WS K-M-N / OS K-N-M | `chunked_k16` | 0.005641 | 0.005372 | 0.080651 | 15,872 |
| `attn_q_proj` | bf16 | 16x16 | OS M-N-K | `os_seq_k` | 0.009072 | 0.005784 | 0.076238 | 12,032 |
| `attn_q_proj` | bf16 | 8x8 | OS M-N-K | `os_seq_k` | 0.009072 | 0.005784 | 0.076238 | 45,568 |
| `mlp_down_proj` | bf16 | 16x16 | WS K-M-N / OS K-N-M | `chunked_k16` | 0.007175 | 0.005865 | 0.025038 | 15,872 |
| `mlp_down_proj` | bf16 | 8x8 | OS M-N-K | `os_seq_k` | 0.019448 | 0.017391 | 0.058732 | 45,568 |
| `attn_q_proj` | fp8_e4m3 | 16x16 | WS K-M-N / OS K-N-M | `chunked_k16` | 0.005245 | 0.004805 | 0.086342 | 15,872 |
| `attn_q_proj` | fp8_e4m3 | 8x8 | OS M-N-K | `os_seq_k` | 0.009159 | 0.004951 | 0.076210 | 45,568 |
| `mlp_down_proj` | fp8_e4m3 | 16x16 | WS K-M-N / OS K-N-M | `chunked_k16` | 0.007262 | 0.006795 | 0.023582 | 15,872 |
| `mlp_down_proj` | fp8_e4m3 | 8x8 | OS M-N-K | `os_seq_k` | 0.018960 | 0.015762 | 0.048489 | 45,568 |

Every row, including cosine, RMSE, `e2e_*`, utilisation, weight loads and drains, is in `results/ablation_summary.csv`.

![Drift by accumulator precision and dataflow](../../figures/drift_by_precision_and_dataflow.png)

![Accuracy vs simulated cycles](../../figures/drift_vs_cycles_pareto.png)

![Tail error and quantisation breakdown](../../figures/tail_outlier_and_quantization_breakdown.png)

## Limits

- K and N are sliced to 256. Full-size projections (K up to 1536) drift more, as [projection-impact](projection-impact.md) shows.
- Each matmul is isolated, with no propagation through the model.
- Cycle accounting is idealised: no DRAM bandwidth and no double buffering.

## Reproduce

```bash
uv run python scripts/run_experiments.py --source huggingface && uv run python scripts/make_charts.py
```

The original run took 29.3 s. The vectorised engine reproduces all 144 x 37 cells exactly in 3.7 s ([performance](performance.md)).
