# SystolicDrift model-impact report: `20261203T213953Z_45b63a62`

## 1. Validity checks

- Baseline run-to-run determinism (same process, tolerance 0): **PASS** (max logit diff 0.000e+00, max hidden diff 0.000e+00).
- Baseline vs control (hook installed, original output replayed through the restore path, tolerance 0.0): **PASS** for 12/12 targets.
- Intervention repeatability (`L0.q_proj.fp32in_fp64acc_ws`, prompt `factual_capitals`, tolerance 0): **PASS**.
- Hidden states upstream of the intervened layer bitwise unchanged: **PASS**.

## 2. Setup

- Model: `HuggingFaceTB/SmolLM2-135M` (revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`), `llama`, 30 layers, dtype `float32`, attention `sdpa`.
- Backend: `cpu`, torch 2.15.0, transformers 5.24.1, numpy 2.5.5, Python 3.12.15, macOS-27.2.1-arm64-arm-64bit, 4 threads, deterministic algorithms True.
- Workload: 4 prompts, 80 teacher-forced positions, batch size 1, no padding, no KV cache, max_seq_len 32. Prompt text stored: False (ids and SHA-256 hashes in manifest).
- Behavioural reference: baseline: unmodified model forward pass on cpu in float32 (not mathematically exact).
- Projection-local reference: FP64 NumPy matmul of the captured activation and weight, unquantised (ref_exact) and after one-time quantisation to the config input_dtype (ref_quantized).

SystolicDrift configurations (one projection replaced per run):

| label | operands | accumulator | reduction | array | purpose |
| --- | --- | --- | --- | --- | --- |
| `fp32in_fp64acc_ws` | fp32 | fp64 | systolic weight_stationary M-N-K | 16x16 | High-precision injection: FP32 operands (a no-op for an FP32 model), FP64 accumulation. Measures sensitivity to replacing the backend's FP32 result with a more accurate one (the injection noise floor). |
| `bf16in_fp32acc_ws` | bf16 | fp32 | systolic weight_stationary M-N-K | 16x16 | BF16 operand quantisation, FP32 accumulation. Versus the noise floor: input quantisation (accumulator FP64 to FP32 is a second-order change). |
| `bf16in_bf16acc_ws` | bf16 | bf16 | systolic weight_stationary M-N-K | 16x16 | BF16 operands, BF16 accumulation, chunked K reduction (K tile 16). Versus bf16in_fp32acc_ws: accumulator precision only. |
| `bf16in_bf16acc_os_seq` | bf16 | bf16 | systolic output_stationary M-N-K | 16x16 | BF16 operands, BF16 accumulation, sequential full-K reduction (OS M-N-K). Versus bf16in_bf16acc_ws: reduction order only. |
| `fp8e4m3in_fp32acc_ws` | fp8_e4m3 | fp32 | systolic weight_stationary M-N-K | 16x16 | Unscaled FP8 E4M3 operand quantisation (saturating, no per-tensor or block scale), FP32 accumulation. Versus bf16in_fp32acc_ws: input format only. |

## 3. Projection error and final-logit impact

`injected` = replacement vs original module output (what the model received). `accum` = simulator vs FP64 on identical quantised operands. `quant` = FP64 quantised vs FP64 unquantised. All are relative L2 over all evaluated rows. KL is KL(P_baseline || P_intervention) in nats per position. Ratio = logit rel L2 / injected rel L2 (descriptive, not a universal layer property). For the high-precision `fp32in_fp64acc_ws` injection the injected deviation is at the backend's own rounding level, so its ratio mainly reflects downstream FP32 re-rounding, not amplification.

| layer | proj | config | injected | accum | quant | logit rel L2 | KL mean | KL max | flips | top-5 overlap | ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | q_proj | `fp32in_fp64acc_ws` | 3.453e-07 | 8.921e-18 | 0.000e+00 | 1.507e-06 | 2.269e-11 | 1.478e-10 | 0/80 | 1.0000 | 4.37 |
| 0 | q_proj | `bf16in_fp32acc_ws` | 8.986e-04 | 9.272e-08 | 8.986e-04 | 5.974e-05 | 8.833e-09 | 9.392e-08 | 0/80 | 1.0000 | 0.0665 |
| 0 | q_proj | `bf16in_bf16acc_ws` | 6.546e-03 | 6.471e-03 | 8.986e-04 | 2.161e-04 | 1.515e-07 | 2.048e-06 | 0/80 | 1.0000 | 0.033 |
| 0 | q_proj | `bf16in_bf16acc_os_seq` | 2.004e-02 | 1.998e-02 | 8.986e-04 | 6.632e-04 | 1.335e-06 | 2.146e-05 | 0/80 | 1.0000 | 0.0331 |
| 0 | q_proj | `fp8e4m3in_fp32acc_ws` | 1.950e-02 | 0.000e+00 | 1.950e-02 | 9.766e-04 | 2.729e-06 | 2.138e-05 | 0/80 | 1.0000 | 0.0501 |
| 0 | v_proj | `fp32in_fp64acc_ws` | 3.962e-07 | 9.873e-18 | 0.000e+00 | 1.640e-06 | 2.554e-11 | 1.391e-10 | 0/80 | 1.0000 | 4.14 |
| 0 | v_proj | `bf16in_fp32acc_ws` | 1.565e-03 | 1.137e-07 | 1.565e-03 | 1.979e-04 | 2.208e-07 | 2.612e-06 | 0/80 | 1.0000 | 0.127 |
| 0 | v_proj | `bf16in_bf16acc_ws` | 8.836e-03 | 8.648e-03 | 1.565e-03 | 1.504e-03 | 7.263e-06 | 9.401e-05 | 0/80 | 1.0000 | 0.17 |
| 0 | v_proj | `bf16in_bf16acc_os_seq` | 2.661e-02 | 2.660e-02 | 1.565e-03 | 8.497e-03 | 2.070e-04 | 3.233e-03 | 0/80 | 1.0000 | 0.319 |
| 0 | v_proj | `fp8e4m3in_fp32acc_ws` | 3.914e-02 | 0.000e+00 | 3.914e-02 | 7.505e-03 | 1.397e-04 | 3.336e-03 | 0/80 | 0.9925 | 0.192 |
| 0 | o_proj | `fp32in_fp64acc_ws` | 3.542e-07 | 1.123e-17 | 0.000e+00 | 1.818e-06 | 2.858e-11 | 3.007e-10 | 0/80 | 1.0000 | 5.13 |
| 0 | o_proj | `bf16in_fp32acc_ws` | 1.183e-03 | 1.069e-07 | 1.183e-03 | 3.643e-04 | 2.770e-07 | 2.741e-06 | 0/80 | 1.0000 | 0.308 |
| 0 | o_proj | `bf16in_bf16acc_ws` | 7.127e-03 | 7.063e-03 | 1.183e-03 | 3.429e-03 | 3.021e-05 | 3.330e-04 | 0/80 | 0.9975 | 0.481 |
| 0 | o_proj | `bf16in_bf16acc_os_seq` | 1.874e-02 | 1.871e-02 | 1.183e-03 | 8.565e-03 | 1.591e-04 | 2.952e-03 | 0/80 | 0.9850 | 0.457 |
| 0 | o_proj | `fp8e4m3in_fp32acc_ws` | 2.640e-02 | 0.000e+00 | 2.640e-02 | 1.378e-02 | 5.167e-04 | 7.877e-03 | 0/80 | 0.9825 | 0.522 |
| 0 | down_proj | `fp32in_fp64acc_ws` | 6.497e-07 | 3.550e-17 | 0.000e+00 | 1.657e-06 | 2.477e-11 | 2.199e-10 | 0/80 | 1.0000 | 2.55 |
| 0 | down_proj | `bf16in_fp32acc_ws` | 1.042e-03 | 1.664e-07 | 1.042e-03 | 9.320e-04 | 9.534e-07 | 2.239e-05 | 0/80 | 0.9975 | 0.894 |
| 0 | down_proj | `bf16in_bf16acc_ws` | 1.131e-02 | 1.125e-02 | 1.042e-03 | 5.903e-03 | 1.033e-04 | 1.305e-03 | 0/80 | 0.9875 | 0.522 |
| 0 | down_proj | `bf16in_bf16acc_os_seq` | 3.412e-02 | 3.410e-02 | 1.042e-03 | 2.229e-02 | 1.245e-03 | 1.941e-02 | 0/80 | 0.9675 | 0.653 |
| 0 | down_proj | `fp8e4m3in_fp32acc_ws` | 2.319e-02 | 0.000e+00 | 2.319e-02 | 1.309e-02 | 3.691e-04 | 4.277e-03 | 0/80 | 0.9900 | 0.564 |
| 15 | q_proj | `fp32in_fp64acc_ws` | 3.908e-07 | 4.079e-18 | 0.000e+00 | 1.044e-06 | 1.420e-11 | 8.279e-11 | 0/80 | 1.0000 | 2.67 |
| 15 | q_proj | `bf16in_fp32acc_ws` | 1.133e-03 | 1.055e-07 | 1.133e-03 | 1.360e-04 | 3.039e-08 | 2.836e-07 | 0/80 | 1.0000 | 0.12 |
| 15 | q_proj | `bf16in_bf16acc_ws` | 7.456e-03 | 7.361e-03 | 1.133e-03 | 1.115e-03 | 4.027e-06 | 4.746e-05 | 0/80 | 0.9975 | 0.15 |
| 15 | q_proj | `bf16in_bf16acc_os_seq` | 2.364e-02 | 2.360e-02 | 1.133e-03 | 4.393e-03 | 2.715e-05 | 3.043e-04 | 0/80 | 0.9950 | 0.186 |
| 15 | q_proj | `fp8e4m3in_fp32acc_ws` | 2.620e-02 | 0.000e+00 | 2.620e-02 | 4.929e-03 | 6.445e-05 | 1.559e-03 | 0/80 | 0.9900 | 0.188 |
| 15 | v_proj | `fp32in_fp64acc_ws` | 4.298e-07 | 4.334e-18 | 0.000e+00 | 1.062e-06 | 1.766e-11 | 1.171e-10 | 0/80 | 1.0000 | 2.47 |
| 15 | v_proj | `bf16in_fp32acc_ws` | 1.610e-03 | 1.119e-07 | 1.610e-03 | 3.615e-04 | 2.033e-07 | 3.255e-06 | 0/80 | 0.9975 | 0.225 |
| 15 | v_proj | `bf16in_bf16acc_ws` | 9.091e-03 | 8.935e-03 | 1.610e-03 | 9.021e-04 | 1.068e-06 | 1.311e-05 | 0/80 | 0.9975 | 0.0992 |
| 15 | v_proj | `bf16in_bf16acc_os_seq` | 2.745e-02 | 2.741e-02 | 1.610e-03 | 1.741e-03 | 6.409e-06 | 6.613e-05 | 0/80 | 0.9975 | 0.0634 |
| 15 | v_proj | `fp8e4m3in_fp32acc_ws` | 3.695e-02 | 0.000e+00 | 3.695e-02 | 4.447e-03 | 3.876e-05 | 2.912e-04 | 0/80 | 0.9925 | 0.12 |
| 15 | o_proj | `fp32in_fp64acc_ws` | 4.503e-07 | 5.853e-18 | 0.000e+00 | 1.089e-06 | 1.792e-11 | 1.512e-10 | 0/80 | 1.0000 | 2.42 |
| 15 | o_proj | `bf16in_fp32acc_ws` | 1.549e-03 | 1.156e-07 | 1.549e-03 | 1.828e-04 | 6.179e-08 | 9.034e-07 | 0/80 | 1.0000 | 0.118 |
| 15 | o_proj | `bf16in_bf16acc_ws` | 8.923e-03 | 8.814e-03 | 1.549e-03 | 9.499e-04 | 1.497e-06 | 9.143e-06 | 0/80 | 0.9975 | 0.106 |
| 15 | o_proj | `bf16in_bf16acc_os_seq` | 2.670e-02 | 2.663e-02 | 1.549e-03 | 3.358e-03 | 2.015e-05 | 7.365e-04 | 0/80 | 0.9875 | 0.126 |
| 15 | o_proj | `fp8e4m3in_fp32acc_ws` | 3.536e-02 | 0.000e+00 | 3.536e-02 | 3.562e-03 | 3.537e-05 | 2.643e-04 | 0/80 | 0.9925 | 0.101 |
| 15 | down_proj | `fp32in_fp64acc_ws` | 6.789e-07 | 1.668e-17 | 0.000e+00 | 1.101e-06 | 1.673e-11 | 1.055e-10 | 0/80 | 1.0000 | 1.62 |
| 15 | down_proj | `bf16in_fp32acc_ws` | 1.642e-03 | 1.768e-07 | 1.642e-03 | 2.676e-04 | 1.493e-07 | 2.015e-06 | 0/80 | 1.0000 | 0.163 |
| 15 | down_proj | `bf16in_bf16acc_ws` | 1.250e-02 | 1.237e-02 | 1.642e-03 | 1.724e-03 | 5.647e-06 | 4.003e-05 | 0/80 | 0.9900 | 0.138 |
| 15 | down_proj | `bf16in_bf16acc_os_seq` | 4.075e-02 | 4.070e-02 | 1.642e-03 | 7.733e-03 | 5.937e-05 | 3.173e-04 | 0/80 | 0.9875 | 0.19 |
| 15 | down_proj | `fp8e4m3in_fp32acc_ws` | 3.606e-02 | 0.000e+00 | 3.606e-02 | 5.602e-03 | 8.505e-05 | 1.087e-03 | 0/80 | 0.9900 | 0.155 |
| 29 | q_proj | `fp32in_fp64acc_ws` | 4.622e-07 | 4.531e-18 | 0.000e+00 | 4.661e-07 | 4.243e-12 | 1.779e-11 | 0/80 | 1.0000 | 1.01 |
| 29 | q_proj | `bf16in_fp32acc_ws` | 1.166e-03 | 1.232e-07 | 1.166e-03 | 1.122e-04 | 2.689e-08 | 2.094e-07 | 0/80 | 1.0000 | 0.0962 |
| 29 | q_proj | `bf16in_bf16acc_ws` | 8.733e-03 | 8.663e-03 | 1.166e-03 | 1.220e-03 | 3.703e-06 | 7.275e-05 | 0/80 | 0.9950 | 0.14 |
| 29 | q_proj | `bf16in_bf16acc_os_seq` | 2.797e-02 | 2.793e-02 | 1.166e-03 | 4.336e-03 | 5.637e-05 | 1.608e-03 | 0/80 | 0.9950 | 0.155 |
| 29 | q_proj | `fp8e4m3in_fp32acc_ws` | 2.840e-02 | 0.000e+00 | 2.840e-02 | 3.148e-03 | 2.503e-05 | 3.007e-04 | 0/80 | 0.9975 | 0.111 |
| 29 | v_proj | `fp32in_fp64acc_ws` | 4.580e-07 | 5.881e-18 | 0.000e+00 | 4.297e-07 | 4.434e-12 | 5.278e-11 | 0/80 | 1.0000 | 0.938 |
| 29 | v_proj | `bf16in_fp32acc_ws` | 1.844e-03 | 1.171e-07 | 1.844e-03 | 2.204e-04 | 5.198e-08 | 8.650e-07 | 0/80 | 1.0000 | 0.12 |
| 29 | v_proj | `bf16in_bf16acc_ws` | 9.993e-03 | 9.809e-03 | 1.844e-03 | 7.614e-04 | 1.253e-06 | 1.525e-05 | 0/80 | 0.9975 | 0.0762 |
| 29 | v_proj | `bf16in_bf16acc_os_seq` | 2.965e-02 | 2.960e-02 | 1.844e-03 | 2.237e-03 | 1.200e-05 | 1.449e-04 | 0/80 | 1.0000 | 0.0754 |
| 29 | v_proj | `fp8e4m3in_fp32acc_ws` | 4.174e-02 | 0.000e+00 | 4.174e-02 | 4.811e-03 | 9.309e-05 | 3.371e-03 | 0/80 | 0.9925 | 0.115 |
| 29 | o_proj | `fp32in_fp64acc_ws` | 4.811e-07 | 4.125e-18 | 0.000e+00 | 4.387e-07 | 3.830e-12 | 3.560e-11 | 0/80 | 1.0000 | 0.912 |
| 29 | o_proj | `bf16in_fp32acc_ws` | 1.530e-03 | 1.230e-07 | 1.530e-03 | 1.593e-04 | 7.959e-08 | 1.429e-06 | 0/80 | 1.0000 | 0.104 |
| 29 | o_proj | `bf16in_bf16acc_ws` | 9.508e-03 | 9.391e-03 | 1.530e-03 | 9.489e-04 | 3.396e-06 | 2.318e-05 | 0/80 | 0.9950 | 0.0998 |
| 29 | o_proj | `bf16in_bf16acc_os_seq` | 2.935e-02 | 2.932e-02 | 1.530e-03 | 2.740e-03 | 2.912e-05 | 2.130e-04 | 0/80 | 0.9975 | 0.0933 |
| 29 | o_proj | `fp8e4m3in_fp32acc_ws` | 3.407e-02 | 0.000e+00 | 3.407e-02 | 2.903e-03 | 3.625e-05 | 3.822e-04 | 0/80 | 0.9925 | 0.0852 |
| 29 | down_proj | `fp32in_fp64acc_ws` | 5.061e-07 | 7.328e-17 | 0.000e+00 | 1.361e-06 | 1.717e-11 | 4.388e-10 | 0/80 | 1.0000 | 2.69 |
| 29 | down_proj | `bf16in_fp32acc_ws` | 8.338e-04 | 1.594e-07 | 8.339e-04 | 1.378e-03 | 1.070e-05 | 2.315e-04 | 0/80 | 0.9975 | 1.65 |
| 29 | down_proj | `bf16in_bf16acc_ws` | 8.160e-03 | 8.114e-03 | 8.339e-04 | 2.133e-02 | 2.135e-03 | 4.778e-02 | 2/80 | 0.9850 | 2.61 |
| 29 | down_proj | `bf16in_bf16acc_os_seq` | 4.637e-02 | 4.646e-02 | 8.339e-04 | 1.160e-01 | 7.398e-02 | 1.956e+00 | 2/80 | 0.9475 | 2.5 |
| 29 | down_proj | `fp8e4m3in_fp32acc_ws` | 2.159e-02 | 1.208e-07 | 2.159e-02 | 5.971e-02 | 1.664e-02 | 3.558e-01 | 4/80 | 0.9600 | 2.77 |

Baseline backend error at the intervened projections (original output vs FP64, rel L2): 3.445e-07 to 6.785e-07. Injected deviations of this order are at the backend's own rounding level.

## 4. Token comparison

8 greedy flips (token ids; reference top-1/top-2 logit margin at the flipped position):

| intervention | prompt | pos | ref id | test id | ref margin | KL |
| --- | --- | --- | --- | --- | --- | --- |
| `L29.down_proj.bf16in_bf16acc_ws` | `factual_capitals` | 0 | 808 | 905 | 0.3526 | 2.441e-02 |
| `L29.down_proj.bf16in_bf16acc_ws` | `science_boiling` | 0 | 30 | 28 | 0.0183 | 2.353e-02 |
| `L29.down_proj.bf16in_bf16acc_os_seq` | `code_fibonacci` | 0 | 2483 | 932 | 0.3865 | 1.204e+00 |
| `L29.down_proj.bf16in_bf16acc_os_seq` | `narrative_village` | 0 | 346 | 260 | 0.4598 | 1.214e+00 |
| `L29.down_proj.fp8e4m3in_fp32acc_ws` | `code_fibonacci` | 0 | 2483 | 932 | 0.3865 | 3.558e-01 |
| `L29.down_proj.fp8e4m3in_fp32acc_ws` | `code_fibonacci` | 16 | 1745 | 1003 | 0.1647 | 6.696e-03 |
| `L29.down_proj.fp8e4m3in_fp32acc_ws` | `science_boiling` | 0 | 30 | 198 | 0.0183 | 2.688e-01 |
| `L29.down_proj.fp8e4m3in_fp32acc_ws` | `science_boiling` | 11 | 30 | 28 | 0.0870 | 2.551e-03 |

Smallest reference top-1/top-2 margin in the workload: 0.0183.

## 5. Execution cost (kept separate)

Simulated cycles come from the SystolicDrift idealised array model (wavefront, preload, drain; no memory system), summed over the per-prompt matmuls; they exist only for systolic-array configurations (`n/a` otherwise). Accumulator models report analytical operation counts instead (promotions, alignment groups), in `projection_metrics.csv` `sim_*` columns. Measured wall-clock time is on `cpu` for this software stack and includes the Python emulator; it is not an estimate of accelerator latency. The two are not comparable quantities.

| intervention | simulated cycles | simulated MACs | measured baseline fwd (s) | measured intervention fwd (s) | measured emulator (s) |
| --- | --- | --- | --- | --- | --- |
| `L0.q_proj.fp32in_fp64acc_ws` | 520992 | 26542080 | 0.248 | 0.220 | 0.039 |
| `L0.q_proj.bf16in_fp32acc_ws` | 520992 | 26542080 | 0.248 | 0.196 | 0.025 |
| `L0.q_proj.bf16in_bf16acc_ws` | 520992 | 26542080 | 0.248 | 0.236 | 0.057 |
| `L0.q_proj.bf16in_bf16acc_os_seq` | 421344 | 26542080 | 0.248 | 0.246 | 0.077 |
| `L0.q_proj.fp8e4m3in_fp32acc_ws` | 520992 | 26542080 | 0.248 | 0.205 | 0.039 |
| `L0.v_proj.fp32in_fp64acc_ws` | 173664 | 8847360 | 0.248 | 0.183 | 0.012 |
| `L0.v_proj.bf16in_fp32acc_ws` | 173664 | 8847360 | 0.248 | 0.177 | 0.009 |
| `L0.v_proj.bf16in_bf16acc_ws` | 173664 | 8847360 | 0.248 | 0.181 | 0.020 |
| `L0.v_proj.bf16in_bf16acc_os_seq` | 140448 | 8847360 | 0.248 | 0.204 | 0.040 |
| `L0.v_proj.fp8e4m3in_fp32acc_ws` | 173664 | 8847360 | 0.248 | 0.179 | 0.018 |
| `L0.o_proj.fp32in_fp64acc_ws` | 520992 | 26542080 | 0.248 | 0.197 | 0.036 |
| `L0.o_proj.bf16in_fp32acc_ws` | 520992 | 26542080 | 0.248 | 0.192 | 0.024 |
| `L0.o_proj.bf16in_bf16acc_ws` | 520992 | 26542080 | 0.248 | 0.223 | 0.055 |
| `L0.o_proj.bf16in_bf16acc_os_seq` | 421344 | 26542080 | 0.248 | 0.249 | 0.076 |
| `L0.o_proj.fp8e4m3in_fp32acc_ws` | 520992 | 26542080 | 0.248 | 0.226 | 0.049 |
| `L0.down_proj.fp32in_fp64acc_ws` | 1389312 | 70778880 | 0.248 | 0.265 | 0.105 |
| `L0.down_proj.bf16in_fp32acc_ws` | 1389312 | 70778880 | 0.248 | 0.227 | 0.065 |
| `L0.down_proj.bf16in_bf16acc_ws` | 1389312 | 70778880 | 0.248 | 0.326 | 0.160 |
| `L0.down_proj.bf16in_bf16acc_os_seq` | 1116864 | 70778880 | 0.248 | 0.368 | 0.205 |
| `L0.down_proj.fp8e4m3in_fp32acc_ws` | 1389312 | 70778880 | 0.248 | 0.270 | 0.102 |
| `L15.q_proj.fp32in_fp64acc_ws` | 520992 | 26542080 | 0.248 | 0.206 | 0.035 |
| `L15.q_proj.bf16in_fp32acc_ws` | 520992 | 26542080 | 0.248 | 0.186 | 0.024 |
| `L15.q_proj.bf16in_bf16acc_ws` | 520992 | 26542080 | 0.248 | 0.219 | 0.055 |
| `L15.q_proj.bf16in_bf16acc_os_seq` | 421344 | 26542080 | 0.248 | 0.262 | 0.080 |
| `L15.q_proj.fp8e4m3in_fp32acc_ws` | 520992 | 26542080 | 0.248 | 0.217 | 0.038 |
| `L15.v_proj.fp32in_fp64acc_ws` | 173664 | 8847360 | 0.248 | 0.178 | 0.012 |
| `L15.v_proj.bf16in_fp32acc_ws` | 173664 | 8847360 | 0.248 | 0.180 | 0.009 |
| `L15.v_proj.bf16in_bf16acc_ws` | 173664 | 8847360 | 0.248 | 0.185 | 0.020 |
| `L15.v_proj.bf16in_bf16acc_os_seq` | 140448 | 8847360 | 0.248 | 0.202 | 0.040 |
| `L15.v_proj.fp8e4m3in_fp32acc_ws` | 173664 | 8847360 | 0.248 | 0.174 | 0.014 |
| `L15.o_proj.fp32in_fp64acc_ws` | 520992 | 26542080 | 0.248 | 0.203 | 0.035 |
| `L15.o_proj.bf16in_fp32acc_ws` | 520992 | 26542080 | 0.248 | 0.195 | 0.024 |
| `L15.o_proj.bf16in_bf16acc_ws` | 520992 | 26542080 | 0.248 | 0.220 | 0.055 |
| `L15.o_proj.bf16in_bf16acc_os_seq` | 421344 | 26542080 | 0.248 | 0.242 | 0.078 |
| `L15.o_proj.fp8e4m3in_fp32acc_ws` | 520992 | 26542080 | 0.248 | 0.209 | 0.038 |
| `L15.down_proj.fp32in_fp64acc_ws` | 1389312 | 70778880 | 0.248 | 0.276 | 0.108 |
| `L15.down_proj.bf16in_fp32acc_ws` | 1389312 | 70778880 | 0.248 | 0.234 | 0.069 |
| `L15.down_proj.bf16in_bf16acc_ws` | 1389312 | 70778880 | 0.248 | 0.333 | 0.164 |
| `L15.down_proj.bf16in_bf16acc_os_seq` | 1116864 | 70778880 | 0.248 | 0.362 | 0.207 |
| `L15.down_proj.fp8e4m3in_fp32acc_ws` | 1389312 | 70778880 | 0.248 | 0.257 | 0.102 |
| `L29.q_proj.fp32in_fp64acc_ws` | 520992 | 26542080 | 0.248 | 0.197 | 0.035 |
| `L29.q_proj.bf16in_fp32acc_ws` | 520992 | 26542080 | 0.248 | 0.183 | 0.025 |
| `L29.q_proj.bf16in_bf16acc_ws` | 520992 | 26542080 | 0.248 | 0.216 | 0.055 |
| `L29.q_proj.bf16in_bf16acc_os_seq` | 421344 | 26542080 | 0.248 | 0.235 | 0.077 |
| `L29.q_proj.fp8e4m3in_fp32acc_ws` | 520992 | 26542080 | 0.248 | 0.201 | 0.040 |
| `L29.v_proj.fp32in_fp64acc_ws` | 173664 | 8847360 | 0.248 | 0.170 | 0.012 |
| `L29.v_proj.bf16in_fp32acc_ws` | 173664 | 8847360 | 0.248 | 0.161 | 0.009 |
| `L29.v_proj.bf16in_bf16acc_ws` | 173664 | 8847360 | 0.248 | 0.185 | 0.021 |
| `L29.v_proj.bf16in_bf16acc_os_seq` | 140448 | 8847360 | 0.248 | 0.202 | 0.039 |
| `L29.v_proj.fp8e4m3in_fp32acc_ws` | 173664 | 8847360 | 0.248 | 0.170 | 0.013 |
| `L29.o_proj.fp32in_fp64acc_ws` | 520992 | 26542080 | 0.248 | 0.195 | 0.036 |
| `L29.o_proj.bf16in_fp32acc_ws` | 520992 | 26542080 | 0.248 | 0.180 | 0.024 |
| `L29.o_proj.bf16in_bf16acc_ws` | 520992 | 26542080 | 0.248 | 0.222 | 0.056 |
| `L29.o_proj.bf16in_bf16acc_os_seq` | 421344 | 26542080 | 0.248 | 0.237 | 0.077 |
| `L29.o_proj.fp8e4m3in_fp32acc_ws` | 520992 | 26542080 | 0.248 | 0.201 | 0.036 |
| `L29.down_proj.fp32in_fp64acc_ws` | 1389312 | 70778880 | 0.248 | 0.270 | 0.104 |
| `L29.down_proj.bf16in_fp32acc_ws` | 1389312 | 70778880 | 0.248 | 0.232 | 0.065 |
| `L29.down_proj.bf16in_bf16acc_ws` | 1389312 | 70778880 | 0.248 | 0.323 | 0.161 |
| `L29.down_proj.bf16in_bf16acc_os_seq` | 1116864 | 70778880 | 0.248 | 0.371 | 0.207 |
| `L29.down_proj.fp8e4m3in_fp32acc_ws` | 1389312 | 70778880 | 0.248 | 0.270 | 0.103 |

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
python scripts/run_model_impact.py --revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2 --output-root systolic-drift-results/rerun/model_impact
```
