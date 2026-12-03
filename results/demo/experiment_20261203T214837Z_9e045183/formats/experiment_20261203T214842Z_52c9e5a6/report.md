# SystolicDrift model-impact report: `20261203T214842Z_52c9e5a6`

## 1. Validity checks

- Baseline run-to-run determinism (same process, tolerance 0): **PASS** (max logit diff 0.000e+00, max hidden diff 0.000e+00).
- Baseline vs control (hook installed, original output replayed through the restore path, tolerance 0.0): **PASS** for 1/1 targets.
- Intervention repeatability (`L2.down_proj.bf16_fp64acc`, prompt `factual_capitals`, tolerance 0): **PASS**.
- Hidden states upstream of the intervened layer bitwise unchanged: **PASS**.

## 2. Setup

- Model: `systolic-drift-demo/random-llama` (revision `None`), `llama`, 4 layers, dtype `float32`, attention `sdpa`.
- Backend: `cpu`, torch 2.15.0, transformers 5.24.1, numpy 2.5.5, Python 3.12.15, macOS-27.2.1-arm64-arm-64bit, 4 threads, deterministic algorithms True.
- Workload: 4 prompts, 128 teacher-forced positions, batch size 1, no padding, no KV cache, max_seq_len 32. Prompt text stored: False (ids and SHA-256 hashes in manifest).
- Behavioural reference: baseline: unmodified model forward pass on cpu in float32 (not mathematically exact).
- Projection-local reference: FP64 NumPy matmul of the captured activation and weight, unquantised (ref_exact) and after one-time quantisation to the config input_dtype (ref_quantized).

SystolicDrift configurations (one projection replaced per run):

| label | operands | accumulator | reduction | array | purpose |
| --- | --- | --- | --- | --- | --- |
| `bf16_fp64acc` | bf16 | fp64 | BLAS | n/a | BF16 operands (element-wise RNE), FP64 accumulation. |
| `fp8t_fp64acc` | fp8_e4m3_tensor | fp64 | BLAS | n/a | FP8 E4M3 operands with one FP32 scale per tensor (amax / 448), FP64 accumulation. Reference for the Hopper-inspired sweep: input quantisation only. |
| `mxfp8e4m3_fp64acc` | mxfp8_e4m3 | fp64 | BLAS | n/a | OCP MXFP8 (E4M3 elements, 32-element blocks along K, E8M0 scales), FP64 accumulation. |
| `mxfp4_fp64acc` | mxfp4 | fp64 | BLAS | n/a | OCP MXFP4 (E2M1 elements, 32-element blocks along K, E8M0 scales), FP64 accumulation. |
| `nvfp4_fp64acc` | nvfp4 | fp64 | BLAS | n/a | NVFP4 (E2M1, E4M3 scale per 16 elements along K, FP32 tensor scale), 1D blocks for both operands, FP64 accumulation. |

## 3. Projection error and final-logit impact

`injected` = replacement vs original module output (what the model received). `accum` = simulator vs FP64 on identical quantised operands. `quant` = FP64 quantised vs FP64 unquantised. All are relative L2 over all evaluated rows. KL is KL(P_baseline || P_intervention) in nats per position. Ratio = logit rel L2 / injected rel L2 (descriptive, not a universal layer property). For the high-precision `fp32in_fp64acc_ws` injection the injected deviation is at the backend's own rounding level, so its ratio mainly reflects downstream FP32 re-rounding, not amplification.

| layer | proj | config | injected | accum | quant | logit rel L2 | KL mean | KL max | flips | top-5 overlap | ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | down_proj | `bf16_fp64acc` | 2.365e-03 | 0.000e+00 | 2.365e-03 | 1.217e-03 | 9.605e-07 | 2.475e-06 | 0/128 | 0.9969 | 0.515 |
| 2 | down_proj | `fp8t_fp64acc` | 3.682e-02 | 0.000e+00 | 3.682e-02 | 1.893e-02 | 2.345e-04 | 5.957e-04 | 4/128 | 0.9703 | 0.514 |
| 2 | down_proj | `mxfp8e4m3_fp64acc` | 4.786e-02 | 0.000e+00 | 4.786e-02 | 2.384e-02 | 3.665e-04 | 1.070e-03 | 3/128 | 0.9703 | 0.498 |
| 2 | down_proj | `mxfp4_fp64acc` | 1.892e-01 | 0.000e+00 | 1.892e-01 | 9.462e-02 | 5.787e-03 | 1.634e-02 | 14/128 | 0.9203 | 0.5 |
| 2 | down_proj | `nvfp4_fp64acc` | 1.341e-01 | 0.000e+00 | 1.341e-01 | 6.844e-02 | 2.991e-03 | 6.295e-03 | 17/128 | 0.9203 | 0.51 |

Baseline backend error at the intervened projections (original output vs FP64, rel L2): 2.832e-07 to 2.832e-07. Injected deviations of this order are at the backend's own rounding level.

## 4. Token comparison

38 greedy flips (token ids; reference top-1/top-2 logit margin at the flipped position):

| intervention | prompt | pos | ref id | test id | ref margin | KL |
| --- | --- | --- | --- | --- | --- | --- |
| `L2.down_proj.fp8t_fp64acc` | `factual_capitals` | 8 | 32 | 243 | 0.0032 | 1.775e-04 |
| `L2.down_proj.fp8t_fp64acc` | `factual_capitals` | 30 | 54 | 217 | 0.0088 | 2.199e-04 |
| `L2.down_proj.fp8t_fp64acc` | `code_fibonacci` | 17 | 136 | 111 | 0.0287 | 4.070e-04 |
| `L2.down_proj.fp8t_fp64acc` | `narrative_village` | 18 | 106 | 228 | 0.0503 | 2.751e-04 |
| `L2.down_proj.mxfp8e4m3_fp64acc` | `factual_capitals` | 30 | 54 | 217 | 0.0088 | 2.422e-04 |
| `L2.down_proj.mxfp8e4m3_fp64acc` | `science_boiling` | 4 | 175 | 251 | 0.0451 | 4.983e-04 |
| `L2.down_proj.mxfp8e4m3_fp64acc` | `narrative_village` | 5 | 256 | 82 | 0.0110 | 3.645e-04 |
| `L2.down_proj.mxfp4_fp64acc` | `factual_capitals` | 16 | 58 | 140 | 0.0520 | 5.198e-03 |
| `L2.down_proj.mxfp4_fp64acc` | `factual_capitals` | 30 | 54 | 217 | 0.0088 | 5.530e-03 |
| `L2.down_proj.mxfp4_fp64acc` | `code_fibonacci` | 13 | 106 | 220 | 0.0717 | 6.495e-03 |
| `L2.down_proj.mxfp4_fp64acc` | `code_fibonacci` | 17 | 136 | 106 | 0.0287 | 6.819e-03 |
| `L2.down_proj.mxfp4_fp64acc` | `code_fibonacci` | 19 | 88 | 126 | 0.0846 | 8.104e-03 |
| `L2.down_proj.mxfp4_fp64acc` | `code_fibonacci` | 21 | 183 | 253 | 0.0602 | 6.744e-03 |
| `L2.down_proj.mxfp4_fp64acc` | `science_boiling` | 4 | 175 | 178 | 0.0451 | 6.889e-03 |
| `L2.down_proj.mxfp4_fp64acc` | `science_boiling` | 8 | 251 | 228 | 0.0357 | 4.576e-03 |
| `L2.down_proj.mxfp4_fp64acc` | `science_boiling` | 12 | 251 | 159 | 0.0991 | 1.488e-02 |
| `L2.down_proj.mxfp4_fp64acc` | `science_boiling` | 17 | 88 | 110 | 0.2214 | 6.833e-03 |
| `L2.down_proj.mxfp4_fp64acc` | `science_boiling` | 20 | 20 | 21 | 0.0970 | 8.076e-03 |
| `L2.down_proj.mxfp4_fp64acc` | `science_boiling` | 30 | 251 | 210 | 0.1862 | 6.520e-03 |
| `L2.down_proj.mxfp4_fp64acc` | `narrative_village` | 21 | 228 | 251 | 0.1405 | 5.698e-03 |
| `L2.down_proj.mxfp4_fp64acc` | `narrative_village` | 31 | 253 | 239 | 0.1555 | 2.321e-03 |
| `L2.down_proj.nvfp4_fp64acc` | `factual_capitals` | 5 | 112 | 54 | 0.0570 | 2.950e-03 |
| `L2.down_proj.nvfp4_fp64acc` | `factual_capitals` | 8 | 32 | 243 | 0.0032 | 1.877e-03 |
| `L2.down_proj.nvfp4_fp64acc` | `factual_capitals` | 11 | 52 | 5 | 0.1326 | 3.647e-03 |
| `L2.down_proj.nvfp4_fp64acc` | `factual_capitals` | 19 | 89 | 168 | 0.0268 | 4.165e-03 |
| `L2.down_proj.nvfp4_fp64acc` | `factual_capitals` | 29 | 64 | 220 | 0.0750 | 2.953e-03 |
| `L2.down_proj.nvfp4_fp64acc` | `factual_capitals` | 30 | 54 | 217 | 0.0088 | 2.921e-03 |
| `L2.down_proj.nvfp4_fp64acc` | `code_fibonacci` | 7 | 29 | 161 | 0.0832 | 2.978e-03 |
| `L2.down_proj.nvfp4_fp64acc` | `code_fibonacci` | 16 | 247 | 137 | 0.0920 | 3.381e-03 |
| `L2.down_proj.nvfp4_fp64acc` | `code_fibonacci` | 17 | 136 | 106 | 0.0287 | 4.430e-03 |
| `L2.down_proj.nvfp4_fp64acc` | `code_fibonacci` | 21 | 183 | 68 | 0.0602 | 4.261e-03 |
| `L2.down_proj.nvfp4_fp64acc` | `code_fibonacci` | 25 | 239 | 106 | 0.0373 | 3.487e-03 |
| `L2.down_proj.nvfp4_fp64acc` | `science_boiling` | 4 | 175 | 178 | 0.0451 | 3.911e-03 |
| `L2.down_proj.nvfp4_fp64acc` | `science_boiling` | 8 | 251 | 228 | 0.0357 | 2.548e-03 |
| `L2.down_proj.nvfp4_fp64acc` | `science_boiling` | 14 | 228 | 71 | 0.1057 | 6.295e-03 |
| `L2.down_proj.nvfp4_fp64acc` | `science_boiling` | 20 | 20 | 165 | 0.0970 | 4.279e-03 |
| `L2.down_proj.nvfp4_fp64acc` | `narrative_village` | 9 | 253 | 124 | 0.0490 | 2.001e-03 |
| `L2.down_proj.nvfp4_fp64acc` | `narrative_village` | 19 | 253 | 228 | 0.0963 | 2.912e-03 |

Smallest reference top-1/top-2 margin in the workload: 0.0032.

## 5. Execution cost (kept separate)

Simulated cycles come from the SystolicDrift idealised array model (wavefront, preload, drain; no memory system), summed over the per-prompt matmuls; they exist only for systolic-array configurations (`n/a` otherwise). Accumulator models report analytical operation counts instead (promotions, alignment groups), in `projection_metrics.csv` `sim_*` columns. Measured wall-clock time is on `cpu` for this software stack and includes the Python emulator; it is not an estimate of accelerator latency. The two are not comparable quantities.

| intervention | simulated cycles | simulated MACs | measured baseline fwd (s) | measured intervention fwd (s) | measured emulator (s) |
| --- | --- | --- | --- | --- | --- |
| `L2.down_proj.bf16_fp64acc` | n/a | 4194304 | 0.005 | 0.005 | 0.001 |
| `L2.down_proj.fp8t_fp64acc` | n/a | 4194304 | 0.005 | 0.007 | 0.001 |
| `L2.down_proj.mxfp8e4m3_fp64acc` | n/a | 4194304 | 0.005 | 0.013 | 0.005 |
| `L2.down_proj.mxfp4_fp64acc` | n/a | 4194304 | 0.005 | 0.019 | 0.008 |
| `L2.down_proj.nvfp4_fp64acc` | n/a | 4194304 | 0.005 | 0.018 | 0.007 |

## 6. Figures

![projection_vs_logit_error.png](figures/projection_vs_logit_error.png)
![hidden_state_propagation.png](figures/hidden_state_propagation.png)

## 7. What was measured, emulated and not tested

- Measured: model forward passes on `cpu` in `float32`; wall-clock times.
- Emulated: the replaced projection's matmul, computed by the SystolicDrift software simulator. This is not a measurement of any physical accelerator.
- One projection is replaced per run. Every other operation, including all other matmuls, attention, normalisation and the LM head, runs in the baseline backend.
- Teacher-forced next-token logits only; no free-running generation.
- Batch size 1 without padding; batch-size and batch-composition effects are not tested.
- Results describe this model, revision, prompt set and backend. A small prompt set cannot establish that a configuration is safe or unsafe in general.
- The propagation ratio is a descriptive ratio of relative errors for this workload.

## 8. Reproduction

Re-run with the configuration in `manifest.json` (model revision, prompt ids, spec, seed). `input_ids` are stored in the manifest, so the token sequences can be checked even when prompt text was not stored.

```bash
systolic-drift demo --output-root systolic-drift-results/rerun/demo --html
```
