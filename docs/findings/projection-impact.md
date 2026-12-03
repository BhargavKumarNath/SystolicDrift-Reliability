# Findings: projection precision impact

Canonical result: `results/model_impact/experiment_20261203T213953Z_45b63a62/`, plus `analysis/position_sensitivity.json` in that directory. Method: [methods/projection-impact.md](../methods/projection-impact.md).

| Item | Value |
| --- | --- |
| Model | `HuggingFaceTB/SmolLM2-135M` @ `93efa2f0`. Llama, 30 layers, hidden 576, MLP 1536, vocab 49,152 |
| Backend | CPU, FP32, SDPA, torch 2.15.0, transformers 5.24.1, 4 threads, deterministic algorithms on |
| Machine | Apple M1, 8 GB, macOS 27.2.1, Python 3.12.15 |
| Workload | 4 prompts (13, 27, 21 and 19 tokens), 80 teacher-forced positions, batch size 1, no BOS (the tokenizer adds none) |
| Targets | Layers 0, 15, 29 x `q_proj`, `v_proj`, `o_proj`, `down_proj`, full shapes, one replaced per run |
| Runs | 12 controls and 60 interventions. 330 s originally, 38 s with the vectorised engine. About 1.1 GB peak RSS |

## Validity

| Check | Result |
| --- | --- |
| Baseline run twice | Bitwise identical logits and hidden states |
| Control vs baseline | Bitwise identical at 12 of 12 targets |
| Hidden states before the intervened layer | Bitwise unchanged in 60 of 60 |
| Intervention repeat | Bitwise identical |
| Second process | All 60 x 63 non-timing metrics, the propagation CSV and every per-position record identical |
| `q_proj` at position 0 | KL exactly 0 at all three layers and every configuration |

The last check is independent of the others. Under causal attention, position 0 attends only to itself, so its attention weight is 1 whatever its query. A hook that mixed up token order would break this.

The FP32 backend's own error at these projections is 3.4e-7 to 6.8e-7 relative L2.

## Summary

1. **The hook is not a confounder.** The FP64-accumulated replacement moves projections by 3.5e-7 to 6.8e-7 (the backend's own level) and the logits by at most 1.8e-6 (mean KL at most 2.9e-11). Every reduced-precision intervention's KL is 389x to 4.3e9x above this floor.
2. **Under BF16 accumulation, accumulation dominates operand quantisation:**

   | Change | Projection rel L2 |
   | --- | --- |
   | BF16 operands, FP32 accumulator | 8.3e-4 to 1.8e-3 (accumulation 9e-8 to 1.8e-7) |
   | plus BF16 accumulator, WS chunks of 16 | 6.5e-3 to 1.2e-2 (5.3x to 10.8x the quantisation error) |
   | plus sequential full-K reduction, OS | 1.9e-2 to 4.6e-2 (2.6x to 5.7x the chunked error) |
   | FP8 E4M3 unscaled, FP32 accumulator | 1.9e-2 to 4.2e-2. Accumulation is exactly 0 at 11 of 12 targets |

   FP8 accumulation is exact at those 11 targets because an E4M3 x E4M3 product has at most 8 significant bits, so the FP32 sums are exact. The exception is layer-29 `down_proj` (K = 1536), at 1.2e-7.
3. **Reduction order matters at the logits.** With identical BF16 operands and accumulators, sequential reduction gives 5.3x to 35x the mean KL of chunked WS, at 0.80x the simulated cycles.
4. **Most projections attenuate, and one amplifies.** The 44 reduced-precision interventions outside layer-29 `down_proj` have:
   - logit/projection ratios of 0.03 to 0.89;
   - no greedy flips;
   - mean KL at most 1.2e-3.

   Layer-29 `down_proj` has a ratio of 1.65 to 2.77 and produced all 8 flips.
5. **The layer-29 effect is concentrated at position 0.** 6 of the 8 flips are at position 0, which predicts from a single token because there is no BOS. The residual stream carries 98.0% to 99.9% of its squared norm at position 0 from layer 11 to layer 27. That is consistent with a fixed relative error turning into a large absolute error there. It is not proven causal.

## Results by target

Each table cell is over 80 positions (logits) or 80 rows (projection).

**Injected projection deviation (rel L2)**

| Layer | Projection | (K, N) | `fp32in_fp64acc_ws` | `bf16in_fp32acc_ws` | `bf16in_bf16acc_ws` | `bf16in_bf16acc_os_seq` | `fp8e4m3in_fp32acc_ws` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | `q_proj` | (576, 576) | 3.45e-07 | 8.99e-04 | 6.55e-03 | 2.00e-02 | 1.95e-02 |
| 0 | `v_proj` | (576, 192) | 3.96e-07 | 1.56e-03 | 8.84e-03 | 2.66e-02 | 3.91e-02 |
| 0 | `o_proj` | (576, 576) | 3.54e-07 | 1.18e-03 | 7.13e-03 | 1.87e-02 | 2.64e-02 |
| 0 | `down_proj` | (1536, 576) | 6.50e-07 | 1.04e-03 | 1.13e-02 | 3.41e-02 | 2.32e-02 |
| 15 | `q_proj` | (576, 576) | 3.91e-07 | 1.13e-03 | 7.46e-03 | 2.36e-02 | 2.62e-02 |
| 15 | `v_proj` | (576, 192) | 4.30e-07 | 1.61e-03 | 9.09e-03 | 2.74e-02 | 3.70e-02 |
| 15 | `o_proj` | (576, 576) | 4.50e-07 | 1.55e-03 | 8.92e-03 | 2.67e-02 | 3.54e-02 |
| 15 | `down_proj` | (1536, 576) | 6.79e-07 | 1.64e-03 | 1.25e-02 | 4.07e-02 | 3.61e-02 |
| 29 | `q_proj` | (576, 576) | 4.62e-07 | 1.17e-03 | 8.73e-03 | 2.80e-02 | 2.84e-02 |
| 29 | `v_proj` | (576, 192) | 4.58e-07 | 1.84e-03 | 9.99e-03 | 2.97e-02 | 4.17e-02 |
| 29 | `o_proj` | (576, 576) | 4.81e-07 | 1.53e-03 | 9.51e-03 | 2.94e-02 | 3.41e-02 |
| 29 | `down_proj` | (1536, 576) | 5.06e-07 | 8.34e-04 | 8.16e-03 | 4.64e-02 | 2.16e-02 |

**Mean KL(P_baseline || P_intervention), nats**

| Layer | Projection | `fp32in_fp64acc_ws` | `bf16in_fp32acc_ws` | `bf16in_bf16acc_ws` | `bf16in_bf16acc_os_seq` | `fp8e4m3in_fp32acc_ws` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | `q_proj` | 2.27e-11 | 8.83e-09 | 1.51e-07 | 1.33e-06 | 2.73e-06 |
| 0 | `v_proj` | 2.55e-11 | 2.21e-07 | 7.26e-06 | 2.07e-04 | 1.40e-04 |
| 0 | `o_proj` | 2.86e-11 | 2.77e-07 | 3.02e-05 | 1.59e-04 | 5.17e-04 |
| 0 | `down_proj` | 2.48e-11 | 9.53e-07 | 1.03e-04 | 1.25e-03 | 3.69e-04 |
| 15 | `q_proj` | 1.42e-11 | 3.04e-08 | 4.03e-06 | 2.71e-05 | 6.45e-05 |
| 15 | `v_proj` | 1.77e-11 | 2.03e-07 | 1.07e-06 | 6.41e-06 | 3.88e-05 |
| 15 | `o_proj` | 1.79e-11 | 6.18e-08 | 1.50e-06 | 2.01e-05 | 3.54e-05 |
| 15 | `down_proj` | 1.67e-11 | 1.49e-07 | 5.65e-06 | 5.94e-05 | 8.51e-05 |
| 29 | `q_proj` | 4.24e-12 | 2.69e-08 | 3.70e-06 | 5.64e-05 | 2.50e-05 |
| 29 | `v_proj` | 4.43e-12 | 5.20e-08 | 1.25e-06 | 1.20e-05 | 9.31e-05 |
| 29 | `o_proj` | 3.83e-12 | 7.96e-08 | 3.40e-06 | 2.91e-05 | 3.62e-05 |
| 29 | `down_proj` | 1.72e-11 | 1.07e-05 | 2.13e-03 | 7.40e-02 | 1.66e-02 |

The final-logit rel L2 and the propagation ratio per target are in the result directory's `report.md` and `projection_metrics.csv`.

**Layer-29 `down_proj`**

| Config | Injected rel L2 | Logit rel L2 | Mean KL | Flips | Mean KL at position 0 | Mean KL at positions >= 1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bf16in_fp32acc_ws` | 8.3e-4 | 1.4e-3 | 1.1e-5 | 0/80 | | |
| `bf16in_bf16acc_ws` | 8.2e-3 | 2.1e-2 | 2.1e-3 | 2/80 | 3.4e-2 | 4.4e-4 |
| `fp8e4m3in_fp32acc_ws` | 2.2e-2 | 6.0e-2 | 1.7e-2 | 4/80 | 2.8e-1 | 2.7e-3 |
| `bf16in_bf16acc_os_seq` | 4.6e-2 | 1.2e-1 | 7.4e-2 | 2/80 | 1.43 | 2.4e-3 |

The table shows that local error size does not predict model impact. Under `bf16in_bf16acc_ws`, this target's injected error is smaller than most other targets', yet its KL is 21x to 14,000x theirs.

Measured magnitudes from the baseline forward pass:
- Layer-29 `down_proj` output norm at position 0 is 5.9x to 7.8x the median of other positions. At the other 11 targets the ratio is 0.06x to 1.4x.
- Position 0's share of the residual stream's squared norm:
  - after layers 11 to 27: 98.0% to 99.9%;
  - after layer 28: 63%;
  - after the final RMSNorm: 4%.
- Position 0's smallest reference top-1/top-2 margin is 0.0183. Both `bf16in_bf16acc_ws` and FP8 flip it. The two flips away from position 0 (FP8 only) have margins of 0.165 and 0.087.

An evaluation that prepends BOS, or excludes position 0, could reach different conclusions.

**Reading the propagation curves.** Relative hidden-state deviation drops sharply after layer 11 for every early intervention, but that is normalisation, not error removal. The total hidden-state norm jumps from 1,240 to 39,307 there, while the absolute deviation holds:
- 0.42 for layer-0 `q_proj` BF16/BF16 WS;
- 9.5 rising to 55 for layer-0 `down_proj`.

![Injected projection error vs mean KL](../../figures/v02_injected_error_vs_kl.png)

![Logit/projection propagation ratio by target](../../figures/v02_propagation_ratio.png)

![Residual-stream propagation of one replaced projection](../../figures/v02_residual_propagation.png)

## Cost

These are layer-15 shapes over the four per-prompt matmuls. Other layers have identical shapes. Simulated cycles come from the idealised array model. Emulator time is the original cycle-stepped Python simulator on the M1. The two are unrelated.

| Projection (K, N) | Dataflow | Simulated cycles | MACs | Emulator time (s) |
| --- | --- | ---: | ---: | ---: |
| `q_proj` (576, 576) | WS | 520,992 | 26,542,080 | 4.47 |
| `q_proj` (576, 576) | OS | 421,344 | 26,542,080 | 4.85 |
| `v_proj` (576, 192) | WS | 173,664 | 8,847,360 | 1.51 |
| `v_proj` (576, 192) | OS | 140,448 | 8,847,360 | 1.64 |
| `o_proj` (576, 576) | WS | 520,992 | 26,542,080 | 4.46 |
| `o_proj` (576, 576) | OS | 421,344 | 26,542,080 | 4.90 |
| `down_proj` (1536, 576) | WS | 1,389,312 | 70,778,880 | 11.83 |
| `down_proj` (1536, 576) | OS | 1,116,864 | 70,778,880 | 12.99 |

The baseline FP32 forward over all four prompts took 0.18 s.

![Projection error vs final-logit impact](../../results/model_impact/experiment_20261203T213953Z_45b63a62/figures/projection_vs_logit_error.png)

![Hidden-state propagation](../../results/model_impact/experiment_20261203T213953Z_45b63a62/figures/hidden_state_propagation.png)

## Limits

- One model and revision, four prompts, 80 positions. A no-flip result does not show a configuration is safe in general.
- One projection replaced per run. Everything else runs in FP32 PyTorch on CPU.
- Teacher-forced, batch size 1, no padding.
- The position-0 mechanism is an interpretation consistent with the measurements, not a demonstrated cause.
- MPS was smoke-tested with one intervention, which matched CPU to about 4 significant figures. Only CPU FP32 was validated by the full sweep.

## Reproduce

```bash
uv run systolic-drift reproduce results/model_impact/experiment_20261203T213953Z_45b63a62 --diff
uv run python scripts/analyze_position_sensitivity.py results/model_impact/experiment_20261203T213953Z_45b63a62
```

The second command re-runs only the baseline forward pass (about 1.1 GB) and writes `analysis/position_sensitivity.json`.
