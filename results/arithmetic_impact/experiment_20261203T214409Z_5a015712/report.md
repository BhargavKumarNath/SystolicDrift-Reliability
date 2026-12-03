# SystolicDrift model-impact report: `20261203T214409Z_5a015712`

## 1. Validity checks

- Baseline run-to-run determinism (same process, tolerance 0): **PASS** (max logit diff 0.000e+00, max hidden diff 0.000e+00).
- Baseline vs control (hook installed, original output replayed through the restore path, tolerance 0.0): **PASS** for 6/6 targets.
- Intervention repeatability (`L0.q_proj.fp8t_fp64acc`, prompt `factual_capitals`, tolerance 0): **PASS**.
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
| `fp8t_fp64acc` | fp8_e4m3_tensor | fp64 | BLAS | n/a | FP8 E4M3 operands with one FP32 scale per tensor (amax / 448), FP64 accumulation. Reference for the Hopper-inspired sweep: input quantisation only. |
| `fp8t_hopper_nc16` | fp8_e4m3_tensor | hopper-inspired 14b/14b, FP32 outer | groups of 16, N_C=16, toward_zero | n/a | Same per-tensor FP8 operands as fp8t_fp64acc; Hopper-inspired accumulation (32-product alignment, 14-bit products and accumulator, truncation toward zero) promoted to FP32 every N_C = 16 products. Versus fp8t_fp64acc: accumulator only (paper-derived emulator, not Hopper hardware). |
| `fp8t_hopper_nc32` | fp8_e4m3_tensor | hopper-inspired 14b/14b, FP32 outer | groups of 32, N_C=32, toward_zero | n/a | Same per-tensor FP8 operands as fp8t_fp64acc; Hopper-inspired accumulation (32-product alignment, 14-bit products and accumulator, truncation toward zero) promoted to FP32 every N_C = 32 products. Versus fp8t_fp64acc: accumulator only (paper-derived emulator, not Hopper hardware). |
| `fp8t_hopper_nc64` | fp8_e4m3_tensor | hopper-inspired 14b/14b, FP32 outer | groups of 32, N_C=64, toward_zero | n/a | Same per-tensor FP8 operands as fp8t_fp64acc; Hopper-inspired accumulation (32-product alignment, 14-bit products and accumulator, truncation toward zero) promoted to FP32 every N_C = 64 products. Versus fp8t_fp64acc: accumulator only (paper-derived emulator, not Hopper hardware). |
| `fp8t_hopper_nc128` | fp8_e4m3_tensor | hopper-inspired 14b/14b, FP32 outer | groups of 32, N_C=128, toward_zero | n/a | Same per-tensor FP8 operands as fp8t_fp64acc; Hopper-inspired accumulation (32-product alignment, 14-bit products and accumulator, truncation toward zero) promoted to FP32 every N_C = 128 products. Versus fp8t_fp64acc: accumulator only (paper-derived emulator, not Hopper hardware). |
| `fp8t_hopper_nc256` | fp8_e4m3_tensor | hopper-inspired 14b/14b, FP32 outer | groups of 32, N_C=256, toward_zero | n/a | Same per-tensor FP8 operands as fp8t_fp64acc; Hopper-inspired accumulation (32-product alignment, 14-bit products and accumulator, truncation toward zero) promoted to FP32 every N_C = 256 products. Versus fp8t_fp64acc: accumulator only (paper-derived emulator, not Hopper hardware). |
| `fp8t_hopper_ncinf` | fp8_e4m3_tensor | hopper-inspired 14b/14b, FP32 outer | groups of 32, N_C=inf, toward_zero | n/a | Same per-tensor FP8 operands as fp8t_fp64acc; Hopper-inspired accumulation (32-product alignment, 14-bit products and accumulator, truncation toward zero) promoted to FP32 every N_C = inf products. Versus fp8t_fp64acc: accumulator only (paper-derived emulator, not Hopper hardware). |
| `bf16_fp64acc` | bf16 | fp64 | BLAS | n/a | BF16 operands (element-wise RNE), FP64 accumulation. |
| `fp8e4m3_fp64acc` | fp8_e4m3 | fp64 | BLAS | n/a | Unscaled FP8 E4M3 operands (saturating, no scale; as in v0.2), FP64 accumulation. |
| `mxfp8e4m3_fp64acc` | mxfp8_e4m3 | fp64 | BLAS | n/a | OCP MXFP8 (E4M3 elements, 32-element blocks along K, E8M0 scales), FP64 accumulation. |
| `mxfp4_fp64acc` | mxfp4 | fp64 | BLAS | n/a | OCP MXFP4 (E2M1 elements, 32-element blocks along K, E8M0 scales), FP64 accumulation. |
| `nvfp4_fp64acc` | nvfp4 | fp64 | BLAS | n/a | NVFP4 (E2M1, E4M3 scale per 16 elements along K, FP32 tensor scale), 1D blocks for both operands, FP64 accumulation. |
| `nvfp4w2d_fp64acc` | A nvfp4 / W nvfp4 2D | fp64 | BLAS | n/a | NVFP4 with 16x16 weight blocks (TE's default for weights), 1x16 activation blocks, FP64 accumulation. Versus nvfp4_fp64acc: weight block geometry only. |
| `bf16_bf16acc_seq_rne` | bf16 | bf16 rne | sequential, full K | n/a | BF16 operands, BF16 accumulator, sequential full-K reduction, round-to-nearest-even (numerically identical to the v0.2 output-stationary M-N-K schedule). |
| `bf16_bf16acc_seq_sr` | bf16 | bf16 stochastic | sequential, full K | n/a | As bf16_bf16acc_seq_rne with stochastic rounding (seed 0, 16 random bits per rounding). Versus seq_rne: rounding policy only. |
| `bf16_bf16acc_seq_kahan` | bf16 | bf16 rne+kahan | sequential, full K | n/a | As bf16_bf16acc_seq_rne with Kahan compensation held in BF16 (one extra register, 4 adds per MAC). Versus seq_rne: compensation only. |
| `bf16_bf16acc_chunk16_rne` | bf16 | bf16 rne | sequential, K chunks of 16 | n/a | As bf16_bf16acc_seq_rne but reduced in fixed 16-element K chunks whose BF16 partial sums are then summed in K order. Versus seq_rne: reduction structure only. |
| `bf16_fp32acc_seq_rne` | bf16 | fp32 rne | sequential, full K | n/a | BF16 operands, FP32 accumulator, sequential. Versus seq_rne: accumulator precision only. |

## 3. Projection error and final-logit impact

`injected` = replacement vs original module output (what the model received). `accum` = simulator vs FP64 on identical quantised operands. `quant` = FP64 quantised vs FP64 unquantised. All are relative L2 over all evaluated rows. KL is KL(P_baseline || P_intervention) in nats per position. Ratio = logit rel L2 / injected rel L2 (descriptive, not a universal layer property). For the high-precision `fp32in_fp64acc_ws` injection the injected deviation is at the backend's own rounding level, so its ratio mainly reflects downstream FP32 re-rounding, not amplification.

| layer | proj | config | injected | accum | quant | logit rel L2 | KL mean | KL max | flips | top-5 overlap | ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | q_proj | `fp8t_fp64acc` | 1.955e-02 | 0.000e+00 | 1.955e-02 | 9.615e-04 | 2.101e-06 | 1.052e-05 | 0/80 | 0.9950 | 0.0492 |
| 0 | q_proj | `fp8t_hopper_nc16` | 1.955e-02 | 6.279e-05 | 1.955e-02 | 9.623e-04 | 2.103e-06 | 1.052e-05 | 0/80 | 0.9950 | 0.0492 |
| 0 | q_proj | `fp8t_hopper_nc32` | 1.955e-02 | 8.970e-05 | 1.955e-02 | 9.621e-04 | 2.105e-06 | 1.051e-05 | 0/80 | 0.9950 | 0.0492 |
| 0 | q_proj | `fp8t_hopper_nc64` | 1.955e-02 | 9.929e-05 | 1.955e-02 | 9.625e-04 | 2.107e-06 | 1.050e-05 | 0/80 | 0.9950 | 0.0492 |
| 0 | q_proj | `fp8t_hopper_nc128` | 1.955e-02 | 1.264e-04 | 1.955e-02 | 9.622e-04 | 2.106e-06 | 1.053e-05 | 0/80 | 0.9950 | 0.0492 |
| 0 | q_proj | `fp8t_hopper_nc256` | 1.955e-02 | 1.810e-04 | 1.955e-02 | 9.614e-04 | 2.102e-06 | 1.052e-05 | 0/80 | 0.9950 | 0.0492 |
| 0 | q_proj | `fp8t_hopper_ncinf` | 1.956e-02 | 3.606e-04 | 1.955e-02 | 9.588e-04 | 2.106e-06 | 1.056e-05 | 0/80 | 0.9950 | 0.049 |
| 0 | q_proj | `bf16_fp64acc` | 8.986e-04 | 0.000e+00 | 8.986e-04 | 5.978e-05 | 8.814e-09 | 9.222e-08 | 0/80 | 1.0000 | 0.0665 |
| 0 | q_proj | `fp8e4m3_fp64acc` | 1.950e-02 | 0.000e+00 | 1.950e-02 | 9.766e-04 | 2.729e-06 | 2.138e-05 | 0/80 | 1.0000 | 0.0501 |
| 0 | q_proj | `mxfp8e4m3_fp64acc` | 3.096e-02 | 0.000e+00 | 3.096e-02 | 1.330e-03 | 4.422e-06 | 3.092e-05 | 0/80 | 0.9925 | 0.0429 |
| 0 | q_proj | `mxfp4_fp64acc` | 1.166e-01 | 0.000e+00 | 1.166e-01 | 5.165e-03 | 7.902e-05 | 7.110e-04 | 0/80 | 0.9875 | 0.0443 |
| 0 | q_proj | `nvfp4_fp64acc` | 4.644e-02 | 0.000e+00 | 4.644e-02 | 2.754e-03 | 1.874e-05 | 1.832e-04 | 0/80 | 0.9900 | 0.0593 |
| 0 | q_proj | `nvfp4w2d_fp64acc` | 6.303e-02 | 0.000e+00 | 6.303e-02 | 3.705e-03 | 3.902e-05 | 3.756e-04 | 0/80 | 0.9950 | 0.0588 |
| 0 | q_proj | `bf16_bf16acc_seq_rne` | 2.004e-02 | 1.998e-02 | 8.986e-04 | 6.632e-04 | 1.335e-06 | 2.146e-05 | 0/80 | 1.0000 | 0.0331 |
| 0 | q_proj | `bf16_bf16acc_seq_sr` | 2.798e-02 | 2.797e-02 | 8.986e-04 | 1.139e-03 | 3.813e-06 | 7.199e-05 | 0/80 | 0.9975 | 0.0407 |
| 0 | q_proj | `bf16_bf16acc_seq_kahan` | 2.259e-03 | 2.078e-03 | 8.986e-04 | 9.833e-05 | 3.201e-08 | 6.700e-07 | 0/80 | 1.0000 | 0.0435 |
| 0 | q_proj | `bf16_bf16acc_chunk16_rne` | 6.546e-03 | 6.471e-03 | 8.986e-04 | 2.161e-04 | 1.515e-07 | 2.048e-06 | 0/80 | 1.0000 | 0.033 |
| 0 | q_proj | `bf16_fp32acc_seq_rne` | 8.986e-04 | 2.607e-07 | 8.986e-04 | 5.967e-05 | 8.796e-09 | 9.383e-08 | 0/80 | 1.0000 | 0.0664 |
| 0 | down_proj | `fp8t_fp64acc` | 2.321e-02 | 0.000e+00 | 2.321e-02 | 1.406e-02 | 3.492e-04 | 2.529e-03 | 0/80 | 0.9900 | 0.606 |
| 0 | down_proj | `fp8t_hopper_nc16` | 2.321e-02 | 6.998e-05 | 2.321e-02 | 1.406e-02 | 3.489e-04 | 2.515e-03 | 0/80 | 0.9900 | 0.606 |
| 0 | down_proj | `fp8t_hopper_nc32` | 2.321e-02 | 1.002e-04 | 2.321e-02 | 1.407e-02 | 3.495e-04 | 2.514e-03 | 0/80 | 0.9900 | 0.606 |
| 0 | down_proj | `fp8t_hopper_nc64` | 2.322e-02 | 1.107e-04 | 2.321e-02 | 1.406e-02 | 3.493e-04 | 2.516e-03 | 0/80 | 0.9900 | 0.606 |
| 0 | down_proj | `fp8t_hopper_nc128` | 2.322e-02 | 1.363e-04 | 2.321e-02 | 1.405e-02 | 3.490e-04 | 2.516e-03 | 0/80 | 0.9900 | 0.605 |
| 0 | down_proj | `fp8t_hopper_nc256` | 2.323e-02 | 1.993e-04 | 2.321e-02 | 1.401e-02 | 3.484e-04 | 2.527e-03 | 0/80 | 0.9900 | 0.603 |
| 0 | down_proj | `fp8t_hopper_ncinf` | 2.338e-02 | 1.164e-03 | 2.321e-02 | 1.380e-02 | 3.454e-04 | 2.580e-03 | 0/80 | 0.9875 | 0.59 |
| 0 | down_proj | `bf16_fp64acc` | 1.042e-03 | 0.000e+00 | 1.042e-03 | 9.323e-04 | 9.541e-07 | 2.246e-05 | 0/80 | 0.9975 | 0.894 |
| 0 | down_proj | `fp8e4m3_fp64acc` | 2.319e-02 | 0.000e+00 | 2.319e-02 | 1.309e-02 | 3.691e-04 | 4.277e-03 | 0/80 | 0.9900 | 0.564 |
| 0 | down_proj | `mxfp8e4m3_fp64acc` | 2.973e-02 | 0.000e+00 | 2.973e-02 | 1.662e-02 | 6.673e-04 | 8.798e-03 | 0/80 | 0.9900 | 0.559 |
| 0 | down_proj | `mxfp4_fp64acc` | 1.282e-01 | 0.000e+00 | 1.282e-01 | 6.818e-02 | 1.160e-02 | 1.677e-01 | 3/80 | 0.9450 | 0.532 |
| 0 | down_proj | `nvfp4_fp64acc` | 7.505e-02 | 0.000e+00 | 7.505e-02 | 3.789e-02 | 3.813e-03 | 4.798e-02 | 4/80 | 0.9675 | 0.505 |
| 0 | down_proj | `nvfp4w2d_fp64acc` | 9.449e-02 | 0.000e+00 | 9.449e-02 | 5.054e-02 | 9.446e-03 | 2.508e-01 | 1/80 | 0.9500 | 0.535 |
| 0 | down_proj | `bf16_bf16acc_seq_rne` | 3.412e-02 | 3.410e-02 | 1.042e-03 | 2.229e-02 | 1.245e-03 | 1.941e-02 | 0/80 | 0.9675 | 0.653 |
| 0 | down_proj | `bf16_bf16acc_seq_sr` | 4.855e-02 | 4.854e-02 | 1.042e-03 | 3.044e-02 | 2.241e-03 | 1.799e-02 | 1/80 | 0.9825 | 0.627 |
| 0 | down_proj | `bf16_bf16acc_seq_kahan` | 2.421e-03 | 2.184e-03 | 1.042e-03 | 1.710e-03 | 7.749e-06 | 1.742e-04 | 0/80 | 0.9925 | 0.706 |
| 0 | down_proj | `bf16_bf16acc_chunk16_rne` | 1.131e-02 | 1.125e-02 | 1.042e-03 | 5.903e-03 | 1.033e-04 | 1.305e-03 | 0/80 | 0.9875 | 0.522 |
| 0 | down_proj | `bf16_fp32acc_seq_rne` | 1.042e-03 | 5.175e-07 | 1.042e-03 | 9.322e-04 | 9.537e-07 | 2.239e-05 | 0/80 | 0.9975 | 0.894 |
| 15 | q_proj | `fp8t_fp64acc` | 2.607e-02 | 0.000e+00 | 2.607e-02 | 4.166e-03 | 2.777e-05 | 3.891e-04 | 0/80 | 0.9950 | 0.16 |
| 15 | q_proj | `fp8t_hopper_nc16` | 2.607e-02 | 6.307e-05 | 2.607e-02 | 4.171e-03 | 2.783e-05 | 3.919e-04 | 0/80 | 0.9950 | 0.16 |
| 15 | q_proj | `fp8t_hopper_nc32` | 2.607e-02 | 9.159e-05 | 2.607e-02 | 4.167e-03 | 2.782e-05 | 3.910e-04 | 0/80 | 0.9950 | 0.16 |
| 15 | q_proj | `fp8t_hopper_nc64` | 2.607e-02 | 1.017e-04 | 2.607e-02 | 4.167e-03 | 2.781e-05 | 3.906e-04 | 0/80 | 0.9950 | 0.16 |
| 15 | q_proj | `fp8t_hopper_nc128` | 2.607e-02 | 1.125e-04 | 2.607e-02 | 4.168e-03 | 2.779e-05 | 3.896e-04 | 0/80 | 0.9950 | 0.16 |
| 15 | q_proj | `fp8t_hopper_nc256` | 2.607e-02 | 1.488e-04 | 2.607e-02 | 4.167e-03 | 2.778e-05 | 3.890e-04 | 0/80 | 0.9950 | 0.16 |
| 15 | q_proj | `fp8t_hopper_ncinf` | 2.604e-02 | 4.083e-04 | 2.607e-02 | 4.168e-03 | 2.788e-05 | 3.923e-04 | 0/80 | 0.9950 | 0.16 |
| 15 | q_proj | `bf16_fp64acc` | 1.133e-03 | 0.000e+00 | 1.133e-03 | 1.360e-04 | 3.026e-08 | 2.810e-07 | 0/80 | 1.0000 | 0.12 |
| 15 | q_proj | `fp8e4m3_fp64acc` | 2.620e-02 | 0.000e+00 | 2.620e-02 | 4.929e-03 | 6.445e-05 | 1.559e-03 | 0/80 | 0.9900 | 0.188 |
| 15 | q_proj | `mxfp8e4m3_fp64acc` | 3.515e-02 | 0.000e+00 | 3.515e-02 | 8.040e-03 | 1.605e-04 | 3.223e-03 | 0/80 | 0.9875 | 0.229 |
| 15 | q_proj | `mxfp4_fp64acc` | 1.634e-01 | 0.000e+00 | 1.634e-01 | 2.219e-02 | 1.492e-03 | 9.467e-03 | 0/80 | 0.9700 | 0.136 |
| 15 | q_proj | `nvfp4_fp64acc` | 9.567e-02 | 0.000e+00 | 9.567e-02 | 1.480e-02 | 4.014e-04 | 5.083e-03 | 0/80 | 0.9750 | 0.155 |
| 15 | q_proj | `nvfp4w2d_fp64acc` | 1.135e-01 | 0.000e+00 | 1.135e-01 | 1.398e-02 | 3.732e-04 | 3.829e-03 | 0/80 | 0.9925 | 0.123 |
| 15 | q_proj | `bf16_bf16acc_seq_rne` | 2.364e-02 | 2.360e-02 | 1.133e-03 | 4.393e-03 | 2.715e-05 | 3.043e-04 | 0/80 | 0.9950 | 0.186 |
| 15 | q_proj | `bf16_bf16acc_seq_sr` | 3.371e-02 | 3.368e-02 | 1.133e-03 | 4.923e-03 | 9.441e-05 | 8.494e-04 | 0/80 | 0.9950 | 0.146 |
| 15 | q_proj | `bf16_bf16acc_seq_kahan` | 2.659e-03 | 2.375e-03 | 1.133e-03 | 4.280e-04 | 3.159e-07 | 2.152e-06 | 0/80 | 0.9975 | 0.161 |
| 15 | q_proj | `bf16_bf16acc_chunk16_rne` | 7.456e-03 | 7.361e-03 | 1.133e-03 | 1.115e-03 | 4.027e-06 | 4.746e-05 | 0/80 | 0.9975 | 0.15 |
| 15 | q_proj | `bf16_fp32acc_seq_rne` | 1.133e-03 | 2.303e-07 | 1.133e-03 | 1.359e-04 | 3.028e-08 | 2.777e-07 | 0/80 | 1.0000 | 0.12 |
| 15 | down_proj | `fp8t_fp64acc` | 3.574e-02 | 0.000e+00 | 3.574e-02 | 5.747e-03 | 6.786e-05 | 1.241e-03 | 0/80 | 0.9875 | 0.161 |
| 15 | down_proj | `fp8t_hopper_nc16` | 3.574e-02 | 6.864e-05 | 3.574e-02 | 5.747e-03 | 6.792e-05 | 1.244e-03 | 0/80 | 0.9875 | 0.161 |
| 15 | down_proj | `fp8t_hopper_nc32` | 3.574e-02 | 9.406e-05 | 3.574e-02 | 5.747e-03 | 6.791e-05 | 1.244e-03 | 0/80 | 0.9875 | 0.161 |
| 15 | down_proj | `fp8t_hopper_nc64` | 3.574e-02 | 1.033e-04 | 3.574e-02 | 5.747e-03 | 6.791e-05 | 1.245e-03 | 0/80 | 0.9875 | 0.161 |
| 15 | down_proj | `fp8t_hopper_nc128` | 3.574e-02 | 1.345e-04 | 3.574e-02 | 5.746e-03 | 6.795e-05 | 1.248e-03 | 0/80 | 0.9875 | 0.161 |
| 15 | down_proj | `fp8t_hopper_nc256` | 3.574e-02 | 2.003e-04 | 3.574e-02 | 5.746e-03 | 6.802e-05 | 1.248e-03 | 0/80 | 0.9875 | 0.161 |
| 15 | down_proj | `fp8t_hopper_ncinf` | 3.574e-02 | 1.071e-03 | 3.574e-02 | 5.752e-03 | 6.887e-05 | 1.277e-03 | 0/80 | 0.9875 | 0.161 |
| 15 | down_proj | `bf16_fp64acc` | 1.642e-03 | 0.000e+00 | 1.642e-03 | 2.678e-04 | 1.492e-07 | 2.010e-06 | 0/80 | 1.0000 | 0.163 |
| 15 | down_proj | `fp8e4m3_fp64acc` | 3.606e-02 | 0.000e+00 | 3.606e-02 | 5.602e-03 | 8.505e-05 | 1.087e-03 | 0/80 | 0.9900 | 0.155 |
| 15 | down_proj | `mxfp8e4m3_fp64acc` | 4.562e-02 | 0.000e+00 | 4.562e-02 | 8.417e-03 | 1.121e-04 | 1.443e-03 | 0/80 | 0.9850 | 0.184 |
| 15 | down_proj | `mxfp4_fp64acc` | 1.831e-01 | 0.000e+00 | 1.831e-01 | 2.964e-02 | 1.844e-03 | 2.206e-02 | 1/80 | 0.9675 | 0.162 |
| 15 | down_proj | `nvfp4_fp64acc` | 1.250e-01 | 0.000e+00 | 1.250e-01 | 1.735e-02 | 9.228e-04 | 1.610e-02 | 1/80 | 0.9800 | 0.139 |
| 15 | down_proj | `nvfp4w2d_fp64acc` | 1.446e-01 | 0.000e+00 | 1.446e-01 | 2.139e-02 | 8.819e-04 | 4.650e-03 | 0/80 | 0.9775 | 0.148 |
| 15 | down_proj | `bf16_bf16acc_seq_rne` | 4.075e-02 | 4.070e-02 | 1.642e-03 | 7.733e-03 | 5.937e-05 | 3.173e-04 | 0/80 | 0.9875 | 0.19 |
| 15 | down_proj | `bf16_bf16acc_seq_sr` | 5.878e-02 | 5.876e-02 | 1.642e-03 | 6.293e-03 | 1.188e-04 | 6.874e-04 | 0/80 | 0.9900 | 0.107 |
| 15 | down_proj | `bf16_bf16acc_seq_kahan` | 3.274e-03 | 2.811e-03 | 1.642e-03 | 5.140e-04 | 3.983e-07 | 2.168e-06 | 0/80 | 1.0000 | 0.157 |
| 15 | down_proj | `bf16_bf16acc_chunk16_rne` | 1.250e-02 | 1.237e-02 | 1.642e-03 | 1.724e-03 | 5.647e-06 | 4.003e-05 | 0/80 | 0.9900 | 0.138 |
| 15 | down_proj | `bf16_fp32acc_seq_rne` | 1.642e-03 | 4.107e-07 | 1.642e-03 | 2.675e-04 | 1.492e-07 | 2.006e-06 | 0/80 | 1.0000 | 0.163 |
| 29 | q_proj | `fp8t_fp64acc` | 2.905e-02 | 0.000e+00 | 2.905e-02 | 2.656e-03 | 2.655e-05 | 3.614e-04 | 0/80 | 0.9975 | 0.0914 |
| 29 | q_proj | `fp8t_hopper_nc16` | 2.905e-02 | 7.809e-05 | 2.905e-02 | 2.653e-03 | 2.653e-05 | 3.615e-04 | 0/80 | 0.9975 | 0.0913 |
| 29 | q_proj | `fp8t_hopper_nc32` | 2.905e-02 | 1.185e-04 | 2.905e-02 | 2.654e-03 | 2.655e-05 | 3.614e-04 | 0/80 | 0.9975 | 0.0914 |
| 29 | q_proj | `fp8t_hopper_nc64` | 2.905e-02 | 1.278e-04 | 2.905e-02 | 2.654e-03 | 2.656e-05 | 3.615e-04 | 0/80 | 0.9975 | 0.0914 |
| 29 | q_proj | `fp8t_hopper_nc128` | 2.905e-02 | 1.579e-04 | 2.905e-02 | 2.653e-03 | 2.655e-05 | 3.610e-04 | 0/80 | 0.9975 | 0.0913 |
| 29 | q_proj | `fp8t_hopper_nc256` | 2.904e-02 | 2.498e-04 | 2.905e-02 | 2.652e-03 | 2.659e-05 | 3.612e-04 | 0/80 | 0.9975 | 0.0913 |
| 29 | q_proj | `fp8t_hopper_ncinf` | 2.903e-02 | 5.489e-04 | 2.905e-02 | 2.650e-03 | 2.660e-05 | 3.599e-04 | 0/80 | 0.9975 | 0.0913 |
| 29 | q_proj | `bf16_fp64acc` | 1.166e-03 | 0.000e+00 | 1.166e-03 | 1.122e-04 | 2.689e-08 | 2.098e-07 | 0/80 | 1.0000 | 0.0962 |
| 29 | q_proj | `fp8e4m3_fp64acc` | 2.840e-02 | 0.000e+00 | 2.840e-02 | 3.148e-03 | 2.503e-05 | 3.007e-04 | 0/80 | 0.9975 | 0.111 |
| 29 | q_proj | `mxfp8e4m3_fp64acc` | 3.405e-02 | 0.000e+00 | 3.405e-02 | 3.767e-03 | 3.052e-05 | 4.307e-04 | 0/80 | 0.9950 | 0.111 |
| 29 | q_proj | `mxfp4_fp64acc` | 1.571e-01 | 0.000e+00 | 1.571e-01 | 1.337e-02 | 5.378e-04 | 6.693e-03 | 0/80 | 0.9900 | 0.0851 |
| 29 | q_proj | `nvfp4_fp64acc` | 8.792e-02 | 0.000e+00 | 8.792e-02 | 6.151e-03 | 1.276e-04 | 1.385e-03 | 0/80 | 0.9950 | 0.07 |
| 29 | q_proj | `nvfp4w2d_fp64acc` | 1.101e-01 | 0.000e+00 | 1.101e-01 | 1.308e-02 | 3.425e-04 | 3.314e-03 | 0/80 | 0.9925 | 0.119 |
| 29 | q_proj | `bf16_bf16acc_seq_rne` | 2.797e-02 | 2.793e-02 | 1.166e-03 | 4.336e-03 | 5.637e-05 | 1.608e-03 | 0/80 | 0.9950 | 0.155 |
| 29 | q_proj | `bf16_bf16acc_seq_sr` | 4.028e-02 | 4.026e-02 | 1.166e-03 | 6.719e-03 | 8.023e-05 | 8.935e-04 | 0/80 | 0.9900 | 0.167 |
| 29 | q_proj | `bf16_bf16acc_seq_kahan` | 2.707e-03 | 2.455e-03 | 1.166e-03 | 3.179e-04 | 3.143e-07 | 3.311e-06 | 0/80 | 1.0000 | 0.117 |
| 29 | q_proj | `bf16_bf16acc_chunk16_rne` | 8.733e-03 | 8.663e-03 | 1.166e-03 | 1.220e-03 | 3.703e-06 | 7.275e-05 | 0/80 | 0.9950 | 0.14 |
| 29 | q_proj | `bf16_fp32acc_seq_rne` | 1.166e-03 | 2.864e-07 | 1.166e-03 | 1.122e-04 | 2.696e-08 | 2.120e-07 | 0/80 | 1.0000 | 0.0963 |
| 29 | down_proj | `fp8t_fp64acc` | 1.967e-02 | 0.000e+00 | 1.967e-02 | 4.195e-02 | 9.209e-03 | 2.277e-01 | 2/80 | 0.9725 | 2.13 |
| 29 | down_proj | `fp8t_hopper_nc16` | 1.967e-02 | 6.243e-05 | 1.967e-02 | 4.203e-02 | 9.207e-03 | 2.278e-01 | 2/80 | 0.9725 | 2.14 |
| 29 | down_proj | `fp8t_hopper_nc32` | 1.964e-02 | 1.260e-04 | 1.967e-02 | 4.203e-02 | 9.191e-03 | 2.275e-01 | 2/80 | 0.9725 | 2.14 |
| 29 | down_proj | `fp8t_hopper_nc64` | 1.964e-02 | 1.360e-04 | 1.967e-02 | 4.206e-02 | 9.196e-03 | 2.276e-01 | 2/80 | 0.9725 | 2.14 |
| 29 | down_proj | `fp8t_hopper_nc128` | 1.963e-02 | 1.631e-04 | 1.967e-02 | 4.212e-02 | 9.191e-03 | 2.277e-01 | 2/80 | 0.9725 | 2.15 |
| 29 | down_proj | `fp8t_hopper_nc256` | 1.962e-02 | 2.061e-04 | 1.967e-02 | 4.215e-02 | 9.184e-03 | 2.277e-01 | 2/80 | 0.9725 | 2.15 |
| 29 | down_proj | `fp8t_hopper_ncinf` | 1.947e-02 | 1.028e-03 | 1.967e-02 | 4.362e-02 | 9.167e-03 | 2.286e-01 | 2/80 | 0.9725 | 2.24 |
| 29 | down_proj | `bf16_fp64acc` | 8.338e-04 | 0.000e+00 | 8.339e-04 | 1.378e-03 | 1.070e-05 | 2.315e-04 | 0/80 | 0.9975 | 1.65 |
| 29 | down_proj | `fp8e4m3_fp64acc` | 2.159e-02 | 0.000e+00 | 2.159e-02 | 5.971e-02 | 1.664e-02 | 3.558e-01 | 4/80 | 0.9600 | 2.77 |
| 29 | down_proj | `mxfp8e4m3_fp64acc` | 2.773e-02 | 0.000e+00 | 2.773e-02 | 6.220e-02 | 1.226e-02 | 2.279e-01 | 4/80 | 0.9325 | 2.24 |
| 29 | down_proj | `mxfp4_fp64acc` | 1.263e-01 | 0.000e+00 | 1.263e-01 | 1.951e-01 | 1.697e-01 | 3.582e+00 | 7/80 | 0.8525 | 1.54 |
| 29 | down_proj | `nvfp4_fp64acc` | 6.934e-02 | 0.000e+00 | 6.934e-02 | 8.442e-02 | 1.268e-01 | 2.662e+00 | 6/80 | 0.8975 | 1.22 |
| 29 | down_proj | `nvfp4w2d_fp64acc` | 8.832e-02 | 0.000e+00 | 8.832e-02 | 8.734e-02 | 2.444e-01 | 6.368e+00 | 10/80 | 0.8825 | 0.989 |
| 29 | down_proj | `bf16_bf16acc_seq_rne` | 4.637e-02 | 4.646e-02 | 8.339e-04 | 1.160e-01 | 7.398e-02 | 1.956e+00 | 2/80 | 0.9475 | 2.5 |
| 29 | down_proj | `bf16_bf16acc_seq_sr` | 3.487e-02 | 3.486e-02 | 8.339e-04 | 1.262e-01 | 7.281e-02 | 3.054e+00 | 5/80 | 0.9300 | 3.62 |
| 29 | down_proj | `bf16_bf16acc_seq_kahan` | 2.324e-03 | 2.273e-03 | 8.339e-04 | 5.709e-03 | 2.789e-04 | 1.005e-02 | 1/80 | 0.9950 | 2.46 |
| 29 | down_proj | `bf16_bf16acc_chunk16_rne` | 8.160e-03 | 8.114e-03 | 8.339e-04 | 2.133e-02 | 2.135e-03 | 4.778e-02 | 2/80 | 0.9850 | 2.61 |
| 29 | down_proj | `bf16_fp32acc_seq_rne` | 8.338e-04 | 4.532e-07 | 8.339e-04 | 1.378e-03 | 1.070e-05 | 2.315e-04 | 0/80 | 0.9975 | 1.65 |

Baseline backend error at the intervened projections (original output vs FP64, rel L2): 3.445e-07 to 6.785e-07. Injected deviations of this order are at the backend's own rounding level.

## 4. Token comparison

66 greedy flips (token ids; reference top-1/top-2 logit margin at the flipped position):

| intervention | prompt | pos | ref id | test id | ref margin | KL |
| --- | --- | --- | --- | --- | --- | --- |
| `L0.down_proj.mxfp4_fp64acc` | `code_fibonacci` | 0 | 2483 | 820 | 0.3865 | 6.720e-02 |
| `L0.down_proj.mxfp4_fp64acc` | `code_fibonacci` | 1 | 46477 | 24 | 0.2208 | 1.967e-02 |
| `L0.down_proj.mxfp4_fp64acc` | `science_boiling` | 0 | 30 | 284 | 0.0183 | 2.460e-02 |
| `L0.down_proj.nvfp4_fp64acc` | `code_fibonacci` | 1 | 46477 | 24 | 0.2208 | 8.823e-03 |
| `L0.down_proj.nvfp4_fp64acc` | `science_boiling` | 0 | 30 | 28 | 0.0183 | 5.063e-03 |
| `L0.down_proj.nvfp4_fp64acc` | `science_boiling` | 17 | 16891 | 2779 | 0.1249 | 6.268e-03 |
| `L0.down_proj.nvfp4_fp64acc` | `narrative_village` | 4 | 665 | 281 | 0.1616 | 9.832e-03 |
| `L0.down_proj.nvfp4w2d_fp64acc` | `science_boiling` | 0 | 30 | 28 | 0.0183 | 1.303e-02 |
| `L0.down_proj.bf16_bf16acc_seq_sr` | `science_boiling` | 0 | 30 | 28 | 0.0183 | 5.187e-03 |
| `L15.down_proj.mxfp4_fp64acc` | `code_fibonacci` | 16 | 1745 | 1003 | 0.1647 | 2.206e-02 |
| `L15.down_proj.nvfp4_fp64acc` | `code_fibonacci` | 16 | 1745 | 1003 | 0.1647 | 1.610e-02 |
| `L29.down_proj.fp8t_fp64acc` | `science_boiling` | 0 | 30 | 29 | 0.0183 | 1.399e-01 |
| `L29.down_proj.fp8t_fp64acc` | `science_boiling` | 11 | 30 | 28 | 0.0870 | 3.025e-03 |
| `L29.down_proj.fp8t_hopper_nc16` | `science_boiling` | 0 | 30 | 29 | 0.0183 | 1.401e-01 |
| `L29.down_proj.fp8t_hopper_nc16` | `science_boiling` | 11 | 30 | 28 | 0.0870 | 3.033e-03 |
| `L29.down_proj.fp8t_hopper_nc32` | `science_boiling` | 0 | 30 | 29 | 0.0183 | 1.394e-01 |
| `L29.down_proj.fp8t_hopper_nc32` | `science_boiling` | 11 | 30 | 28 | 0.0870 | 3.033e-03 |
| `L29.down_proj.fp8t_hopper_nc64` | `science_boiling` | 0 | 30 | 29 | 0.0183 | 1.396e-01 |
| `L29.down_proj.fp8t_hopper_nc64` | `science_boiling` | 11 | 30 | 28 | 0.0870 | 3.039e-03 |
| `L29.down_proj.fp8t_hopper_nc128` | `science_boiling` | 0 | 30 | 29 | 0.0183 | 1.393e-01 |
| `L29.down_proj.fp8t_hopper_nc128` | `science_boiling` | 11 | 30 | 28 | 0.0870 | 3.041e-03 |
| `L29.down_proj.fp8t_hopper_nc256` | `science_boiling` | 0 | 30 | 29 | 0.0183 | 1.389e-01 |
| `L29.down_proj.fp8t_hopper_nc256` | `science_boiling` | 11 | 30 | 28 | 0.0870 | 3.048e-03 |
| `L29.down_proj.fp8t_hopper_ncinf` | `science_boiling` | 0 | 30 | 29 | 0.0183 | 1.380e-01 |
| `L29.down_proj.fp8t_hopper_ncinf` | `science_boiling` | 11 | 30 | 28 | 0.0870 | 3.104e-03 |
| `L29.down_proj.fp8e4m3_fp64acc` | `code_fibonacci` | 0 | 2483 | 932 | 0.3865 | 3.558e-01 |
| `L29.down_proj.fp8e4m3_fp64acc` | `code_fibonacci` | 16 | 1745 | 1003 | 0.1647 | 6.696e-03 |
| `L29.down_proj.fp8e4m3_fp64acc` | `science_boiling` | 0 | 30 | 198 | 0.0183 | 2.688e-01 |
| `L29.down_proj.fp8e4m3_fp64acc` | `science_boiling` | 11 | 30 | 28 | 0.0870 | 2.551e-03 |
| `L29.down_proj.mxfp8e4m3_fp64acc` | `code_fibonacci` | 0 | 2483 | 932 | 0.3865 | 1.636e-01 |
| `L29.down_proj.mxfp8e4m3_fp64acc` | `code_fibonacci` | 16 | 1745 | 1003 | 0.1647 | 1.602e-02 |
| `L29.down_proj.mxfp8e4m3_fp64acc` | `science_boiling` | 0 | 30 | 913 | 0.0183 | 1.643e-01 |
| `L29.down_proj.mxfp8e4m3_fp64acc` | `science_boiling` | 11 | 30 | 28 | 0.0870 | 4.383e-03 |
| `L29.down_proj.mxfp4_fp64acc` | `factual_capitals` | 0 | 808 | 37084 | 0.3526 | 3.134e+00 |
| `L29.down_proj.mxfp4_fp64acc` | `factual_capitals` | 8 | 3575 | 2240 | 0.3837 | 7.465e-02 |
| `L29.down_proj.mxfp4_fp64acc` | `code_fibonacci` | 0 | 2483 | 22025 | 0.3865 | 3.582e+00 |
| `L29.down_proj.mxfp4_fp64acc` | `science_boiling` | 0 | 30 | 48296 | 0.0183 | 2.626e+00 |
| `L29.down_proj.mxfp4_fp64acc` | `science_boiling` | 2 | 253 | 216 | 0.1492 | 4.962e-02 |
| `L29.down_proj.mxfp4_fp64acc` | `science_boiling` | 8 | 28 | 365 | 0.1454 | 7.247e-02 |
| `L29.down_proj.mxfp4_fp64acc` | `narrative_village` | 8 | 281 | 32047 | 0.2304 | 2.260e-01 |
| `L29.down_proj.nvfp4_fp64acc` | `factual_capitals` | 0 | 808 | 38772 | 0.3526 | 1.694e+00 |
| `L29.down_proj.nvfp4_fp64acc` | `factual_capitals` | 10 | 4649 | 260 | 1.0038 | 1.899e-01 |
| `L29.down_proj.nvfp4_fp64acc` | `code_fibonacci` | 0 | 2483 | 13591 | 0.3865 | 1.951e+00 |
| `L29.down_proj.nvfp4_fp64acc` | `science_boiling` | 0 | 30 | 38772 | 0.0183 | 1.901e+00 |
| `L29.down_proj.nvfp4_fp64acc` | `narrative_village` | 0 | 346 | 384 | 0.4598 | 2.662e+00 |
| `L29.down_proj.nvfp4_fp64acc` | `narrative_village` | 18 | 761 | 5732 | 0.5397 | 5.711e-02 |
| `L29.down_proj.nvfp4w2d_fp64acc` | `factual_capitals` | 0 | 808 | 18953 | 0.3526 | 3.172e+00 |
| `L29.down_proj.nvfp4w2d_fp64acc` | `factual_capitals` | 5 | 30 | 28 | 0.1519 | 2.038e-02 |
| `L29.down_proj.nvfp4w2d_fp64acc` | `code_fibonacci` | 0 | 2483 | 18953 | 0.3865 | 6.368e+00 |
| `L29.down_proj.nvfp4w2d_fp64acc` | `code_fibonacci` | 1 | 46477 | 24 | 0.2208 | 4.182e-02 |
| `L29.down_proj.nvfp4w2d_fp64acc` | `science_boiling` | 0 | 30 | 18953 | 0.0183 | 4.996e+00 |
| `L29.down_proj.nvfp4w2d_fp64acc` | `science_boiling` | 11 | 30 | 28 | 0.0870 | 1.434e-02 |
| `L29.down_proj.nvfp4w2d_fp64acc` | `science_boiling` | 17 | 16891 | 2779 | 0.1249 | 2.506e-02 |
| `L29.down_proj.nvfp4w2d_fp64acc` | `narrative_village` | 0 | 346 | 18953 | 0.4598 | 3.101e+00 |
| `L29.down_proj.nvfp4w2d_fp64acc` | `narrative_village` | 8 | 281 | 32047 | 0.2304 | 7.651e-02 |
| `L29.down_proj.nvfp4w2d_fp64acc` | `narrative_village` | 16 | 4166 | 555 | 0.0615 | 2.536e-02 |
| `L29.down_proj.bf16_bf16acc_seq_rne` | `code_fibonacci` | 0 | 2483 | 932 | 0.3865 | 1.204e+00 |
| `L29.down_proj.bf16_bf16acc_seq_rne` | `narrative_village` | 0 | 346 | 260 | 0.4598 | 1.214e+00 |
| `L29.down_proj.bf16_bf16acc_seq_sr` | `code_fibonacci` | 0 | 2483 | 365 | 0.3865 | 3.054e+00 |
| `L29.down_proj.bf16_bf16acc_seq_sr` | `code_fibonacci` | 1 | 46477 | 24 | 0.2208 | 7.317e-02 |
| `L29.down_proj.bf16_bf16acc_seq_sr` | `science_boiling` | 0 | 30 | 924 | 0.0183 | 1.083e+00 |
| `L29.down_proj.bf16_bf16acc_seq_sr` | `science_boiling` | 11 | 30 | 28 | 0.0870 | 8.062e-03 |
| `L29.down_proj.bf16_bf16acc_seq_sr` | `science_boiling` | 17 | 16891 | 2779 | 0.1249 | 3.511e-02 |
| `L29.down_proj.bf16_bf16acc_seq_kahan` | `science_boiling` | 0 | 30 | 314 | 0.0183 | 5.899e-03 |
| `L29.down_proj.bf16_bf16acc_chunk16_rne` | `factual_capitals` | 0 | 808 | 905 | 0.3526 | 2.441e-02 |
| `L29.down_proj.bf16_bf16acc_chunk16_rne` | `science_boiling` | 0 | 30 | 28 | 0.0183 | 2.353e-02 |

Smallest reference top-1/top-2 margin in the workload: 0.0183.

## 5. Execution cost (kept separate)

Simulated cycles come from the SystolicDrift idealised array model (wavefront, preload, drain; no memory system), summed over the per-prompt matmuls; they exist only for systolic-array configurations (`n/a` otherwise). Accumulator models report analytical operation counts instead (promotions, alignment groups), in `projection_metrics.csv` `sim_*` columns. Measured wall-clock time is on `cpu` for this software stack and includes the Python emulator; it is not an estimate of accelerator latency. The two are not comparable quantities.

| intervention | simulated cycles | simulated MACs | measured baseline fwd (s) | measured intervention fwd (s) | measured emulator (s) |
| --- | --- | --- | --- | --- | --- |
| `L0.q_proj.fp8t_fp64acc` | n/a | 26542080 | 0.181 | 0.184 | 0.013 |
| `L0.q_proj.fp8t_hopper_nc16` | n/a | 26542080 | 0.181 | 0.356 | 0.115 |
| `L0.q_proj.fp8t_hopper_nc32` | n/a | 26542080 | 0.181 | 0.333 | 0.091 |
| `L0.q_proj.fp8t_hopper_nc64` | n/a | 26542080 | 0.181 | 0.268 | 0.074 |
| `L0.q_proj.fp8t_hopper_nc128` | n/a | 26542080 | 0.181 | 0.298 | 0.077 |
| `L0.q_proj.fp8t_hopper_nc256` | n/a | 26542080 | 0.181 | 0.910 | 0.180 |
| `L0.q_proj.fp8t_hopper_ncinf` | n/a | 26542080 | 0.181 | 0.403 | 0.102 |
| `L0.q_proj.bf16_fp64acc` | n/a | 26542080 | 0.181 | 0.233 | 0.004 |
| `L0.q_proj.fp8e4m3_fp64acc` | n/a | 26542080 | 0.181 | 0.242 | 0.019 |
| `L0.q_proj.mxfp8e4m3_fp64acc` | n/a | 26542080 | 0.181 | 0.289 | 0.037 |
| `L0.q_proj.mxfp4_fp64acc` | n/a | 26542080 | 0.181 | 0.308 | 0.063 |
| `L0.q_proj.nvfp4_fp64acc` | n/a | 26542080 | 0.181 | 0.299 | 0.056 |
| `L0.q_proj.nvfp4w2d_fp64acc` | n/a | 26542080 | 0.181 | 0.251 | 0.048 |
| `L0.q_proj.bf16_bf16acc_seq_rne` | n/a | 26542080 | 0.181 | 0.245 | 0.080 |
| `L0.q_proj.bf16_bf16acc_seq_sr` | n/a | 26542080 | 0.181 | 0.378 | 0.215 |
| `L0.q_proj.bf16_bf16acc_seq_kahan` | n/a | 26542080 | 0.181 | 0.333 | 0.168 |
| `L0.q_proj.bf16_bf16acc_chunk16_rne` | n/a | 26542080 | 0.181 | 0.278 | 0.086 |
| `L0.q_proj.bf16_fp32acc_seq_rne` | n/a | 26542080 | 0.181 | 0.248 | 0.028 |
| `L0.down_proj.fp8t_fp64acc` | n/a | 70778880 | 0.181 | 0.321 | 0.042 |
| `L0.down_proj.fp8t_hopper_nc16` | n/a | 70778880 | 0.181 | 0.531 | 0.251 |
| `L0.down_proj.fp8t_hopper_nc32` | n/a | 70778880 | 0.181 | 0.508 | 0.241 |
| `L0.down_proj.fp8t_hopper_nc64` | n/a | 70778880 | 0.181 | 0.522 | 0.241 |
| `L0.down_proj.fp8t_hopper_nc128` | n/a | 70778880 | 0.181 | 0.517 | 0.243 |
| `L0.down_proj.fp8t_hopper_nc256` | n/a | 70778880 | 0.181 | 0.537 | 0.270 |
| `L0.down_proj.fp8t_hopper_ncinf` | n/a | 70778880 | 0.181 | 0.490 | 0.228 |
| `L0.down_proj.bf16_fp64acc` | n/a | 70778880 | 0.181 | 0.279 | 0.007 |
| `L0.down_proj.fp8e4m3_fp64acc` | n/a | 70778880 | 0.181 | 0.361 | 0.055 |
| `L0.down_proj.mxfp8e4m3_fp64acc` | n/a | 70778880 | 0.181 | 0.408 | 0.099 |
| `L0.down_proj.mxfp4_fp64acc` | n/a | 70778880 | 0.181 | 0.570 | 0.186 |
| `L0.down_proj.nvfp4_fp64acc` | n/a | 70778880 | 0.181 | 0.547 | 0.164 |
| `L0.down_proj.nvfp4w2d_fp64acc` | n/a | 70778880 | 0.181 | 0.624 | 0.157 |
| `L0.down_proj.bf16_bf16acc_seq_rne` | n/a | 70778880 | 0.181 | 0.391 | 0.206 |
| `L0.down_proj.bf16_bf16acc_seq_sr` | n/a | 70778880 | 0.181 | 0.731 | 0.566 |
| `L0.down_proj.bf16_bf16acc_seq_kahan` | n/a | 70778880 | 0.181 | 0.726 | 0.483 |
| `L0.down_proj.bf16_bf16acc_chunk16_rne` | n/a | 70778880 | 0.181 | 0.425 | 0.228 |
| `L0.down_proj.bf16_fp32acc_seq_rne` | n/a | 70778880 | 0.181 | 0.278 | 0.075 |
| `L15.q_proj.fp8t_fp64acc` | n/a | 26542080 | 0.181 | 0.196 | 0.012 |
| `L15.q_proj.fp8t_hopper_nc16` | n/a | 26542080 | 0.181 | 0.353 | 0.090 |
| `L15.q_proj.fp8t_hopper_nc32` | n/a | 26542080 | 0.181 | 0.362 | 0.106 |
| `L15.q_proj.fp8t_hopper_nc64` | n/a | 26542080 | 0.181 | 0.311 | 0.088 |
| `L15.q_proj.fp8t_hopper_nc128` | n/a | 26542080 | 0.181 | 0.291 | 0.079 |
| `L15.q_proj.fp8t_hopper_nc256` | n/a | 26542080 | 0.181 | 0.312 | 0.090 |
| `L15.q_proj.fp8t_hopper_ncinf` | n/a | 26542080 | 0.181 | 0.303 | 0.081 |
| `L15.q_proj.bf16_fp64acc` | n/a | 26542080 | 0.181 | 0.233 | 0.002 |
| `L15.q_proj.fp8e4m3_fp64acc` | n/a | 26542080 | 0.181 | 0.602 | 0.024 |
| `L15.q_proj.mxfp8e4m3_fp64acc` | n/a | 26542080 | 0.181 | 0.350 | 0.044 |
| `L15.q_proj.mxfp4_fp64acc` | n/a | 26542080 | 0.181 | 0.409 | 0.075 |
| `L15.q_proj.nvfp4_fp64acc` | n/a | 26542080 | 0.181 | 0.430 | 0.071 |
| `L15.q_proj.nvfp4w2d_fp64acc` | n/a | 26542080 | 0.181 | 0.287 | 0.053 |
| `L15.q_proj.bf16_bf16acc_seq_rne` | n/a | 26542080 | 0.181 | 0.240 | 0.077 |
| `L15.q_proj.bf16_bf16acc_seq_sr` | n/a | 26542080 | 0.181 | 0.387 | 0.215 |
| `L15.q_proj.bf16_bf16acc_seq_kahan` | n/a | 26542080 | 0.181 | 0.346 | 0.172 |
| `L15.q_proj.bf16_bf16acc_chunk16_rne` | n/a | 26542080 | 0.181 | 0.528 | 0.123 |
| `L15.q_proj.bf16_fp32acc_seq_rne` | n/a | 26542080 | 0.181 | 0.368 | 0.040 |
| `L15.down_proj.fp8t_fp64acc` | n/a | 70778880 | 0.181 | 0.359 | 0.043 |
| `L15.down_proj.fp8t_hopper_nc16` | n/a | 70778880 | 0.181 | 0.525 | 0.261 |
| `L15.down_proj.fp8t_hopper_nc32` | n/a | 70778880 | 0.181 | 0.408 | 0.196 |
| `L15.down_proj.fp8t_hopper_nc64` | n/a | 70778880 | 0.181 | 0.457 | 0.196 |
| `L15.down_proj.fp8t_hopper_nc128` | n/a | 70778880 | 0.181 | 0.389 | 0.195 |
| `L15.down_proj.fp8t_hopper_nc256` | n/a | 70778880 | 0.181 | 0.376 | 0.186 |
| `L15.down_proj.fp8t_hopper_ncinf` | n/a | 70778880 | 0.181 | 0.375 | 0.186 |
| `L15.down_proj.bf16_fp64acc` | n/a | 70778880 | 0.181 | 0.173 | 0.005 |
| `L15.down_proj.fp8e4m3_fp64acc` | n/a | 70778880 | 0.181 | 0.534 | 0.119 |
| `L15.down_proj.mxfp8e4m3_fp64acc` | n/a | 70778880 | 0.181 | 0.459 | 0.106 |
| `L15.down_proj.mxfp4_fp64acc` | n/a | 70778880 | 0.181 | 0.521 | 0.172 |
| `L15.down_proj.nvfp4_fp64acc` | n/a | 70778880 | 0.181 | 0.462 | 0.149 |
| `L15.down_proj.nvfp4w2d_fp64acc` | n/a | 70778880 | 0.181 | 0.439 | 0.138 |
| `L15.down_proj.bf16_bf16acc_seq_rne` | n/a | 70778880 | 0.181 | 0.367 | 0.204 |
| `L15.down_proj.bf16_bf16acc_seq_sr` | n/a | 70778880 | 0.181 | 0.756 | 0.579 |
| `L15.down_proj.bf16_bf16acc_seq_kahan` | n/a | 70778880 | 0.181 | 0.610 | 0.447 |
| `L15.down_proj.bf16_bf16acc_chunk16_rne` | n/a | 70778880 | 0.181 | 0.377 | 0.211 |
| `L15.down_proj.bf16_fp32acc_seq_rne` | n/a | 70778880 | 0.181 | 0.237 | 0.064 |
| `L29.q_proj.fp8t_fp64acc` | n/a | 26542080 | 0.181 | 0.194 | 0.011 |
| `L29.q_proj.fp8t_hopper_nc16` | n/a | 26542080 | 0.181 | 0.251 | 0.082 |
| `L29.q_proj.fp8t_hopper_nc32` | n/a | 26542080 | 0.181 | 0.250 | 0.072 |
| `L29.q_proj.fp8t_hopper_nc64` | n/a | 26542080 | 0.181 | 0.322 | 0.077 |
| `L29.q_proj.fp8t_hopper_nc128` | n/a | 26542080 | 0.181 | 0.387 | 0.102 |
| `L29.q_proj.fp8t_hopper_nc256` | n/a | 26542080 | 0.181 | 0.652 | 0.098 |
| `L29.q_proj.fp8t_hopper_ncinf` | n/a | 26542080 | 0.181 | 0.620 | 0.106 |
| `L29.q_proj.bf16_fp64acc` | n/a | 26542080 | 0.181 | 0.320 | 0.003 |
| `L29.q_proj.fp8e4m3_fp64acc` | n/a | 26542080 | 0.181 | 0.198 | 0.019 |
| `L29.q_proj.mxfp8e4m3_fp64acc` | n/a | 26542080 | 0.181 | 0.226 | 0.034 |
| `L29.q_proj.mxfp4_fp64acc` | n/a | 26542080 | 0.181 | 0.421 | 0.077 |
| `L29.q_proj.nvfp4_fp64acc` | n/a | 26542080 | 0.181 | 0.306 | 0.059 |
| `L29.q_proj.nvfp4w2d_fp64acc` | n/a | 26542080 | 0.181 | 0.290 | 0.054 |
| `L29.q_proj.bf16_bf16acc_seq_rne` | n/a | 26542080 | 0.181 | 0.287 | 0.082 |
| `L29.q_proj.bf16_bf16acc_seq_sr` | n/a | 26542080 | 0.181 | 0.388 | 0.214 |
| `L29.q_proj.bf16_bf16acc_seq_kahan` | n/a | 26542080 | 0.181 | 0.338 | 0.176 |
| `L29.q_proj.bf16_bf16acc_chunk16_rne` | n/a | 26542080 | 0.181 | 0.260 | 0.082 |
| `L29.q_proj.bf16_fp32acc_seq_rne` | n/a | 26542080 | 0.181 | 0.217 | 0.022 |
| `L29.down_proj.fp8t_fp64acc` | n/a | 70778880 | 0.181 | 0.265 | 0.035 |
| `L29.down_proj.fp8t_hopper_nc16` | n/a | 70778880 | 0.181 | 0.402 | 0.213 |
| `L29.down_proj.fp8t_hopper_nc32` | n/a | 70778880 | 0.181 | 0.379 | 0.191 |
| `L29.down_proj.fp8t_hopper_nc64` | n/a | 70778880 | 0.181 | 0.365 | 0.185 |
| `L29.down_proj.fp8t_hopper_nc128` | n/a | 70778880 | 0.181 | 0.379 | 0.187 |
| `L29.down_proj.fp8t_hopper_nc256` | n/a | 70778880 | 0.181 | 0.368 | 0.185 |
| `L29.down_proj.fp8t_hopper_ncinf` | n/a | 70778880 | 0.181 | 0.364 | 0.182 |
| `L29.down_proj.bf16_fp64acc` | n/a | 70778880 | 0.181 | 0.169 | 0.005 |
| `L29.down_proj.fp8e4m3_fp64acc` | n/a | 70778880 | 0.181 | 0.244 | 0.040 |
| `L29.down_proj.mxfp8e4m3_fp64acc` | n/a | 70778880 | 0.181 | 0.304 | 0.071 |
| `L29.down_proj.mxfp4_fp64acc` | n/a | 70778880 | 0.181 | 0.472 | 0.160 |
| `L29.down_proj.nvfp4_fp64acc` | n/a | 70778880 | 0.181 | 0.455 | 0.146 |
| `L29.down_proj.nvfp4w2d_fp64acc` | n/a | 70778880 | 0.181 | 0.433 | 0.137 |
| `L29.down_proj.bf16_bf16acc_seq_rne` | n/a | 70778880 | 0.181 | 0.361 | 0.202 |
| `L29.down_proj.bf16_bf16acc_seq_sr` | n/a | 70778880 | 0.181 | 0.725 | 0.562 |
| `L29.down_proj.bf16_bf16acc_seq_kahan` | n/a | 70778880 | 0.181 | 0.609 | 0.446 |
| `L29.down_proj.bf16_bf16acc_chunk16_rne` | n/a | 70778880 | 0.181 | 0.371 | 0.209 |
| `L29.down_proj.bf16_fp32acc_seq_rne` | n/a | 70778880 | 0.181 | 0.223 | 0.059 |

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
python scripts/run_model_impact.py --revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2 --config-set v0.4 --projections q_proj,down_proj --max-interventions 108 --output-root systolic-drift-results/rerun/arithmetic_impact
```
