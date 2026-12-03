# SystolicDrift v0.4 arithmetic study: `20261203T214414Z_202f47d1`

Matmul-level, NumPy-only, seeded synthetic Gaussian workloads (no model). All results are software emulation; no accelerator was measured. `quant` = FP64 product of quantised operands vs FP64 product of the originals; `accum` = accumulator output vs the quantised FP64 product; `total` = output vs the original FP64 product (all relative L2). `accum max-norm` = max|err| / max|ref_q|. Operation counts are analytical.

## S1. Hopper-inspired accumulation vs promotion interval N_C

Per-tensor FP8 E4M3 operands, identical for every row of one K. Accumulator: 32-product alignment, 14-bit products and accumulator, truncation toward zero, FP32 promotion (paper-derived from DeepSeek-V3 3.3.2 / 3.5.2; not validated on Hopper hardware). `N_C = -` with accumulator `fp64` is the FP64 reference row.

| k | accumulator | promotion_interval | quant_rel_l2 | accum_rel_l2 | accum_max_norm_rel | total_rel_l2 | promotions_per_mac |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | fp64 | - | 3.649e-02 | 0.000e+00 | 0.000e+00 | 3.649e-02 | 0.000e+00 |
| 256 | hopper_inspired | 16 | 3.649e-02 | 3.824e-05 | 3.317e-05 | 3.650e-02 | 6.250e-02 |
| 256 | hopper_inspired | 32 | 3.649e-02 | 4.853e-05 | 5.254e-05 | 3.650e-02 | 3.125e-02 |
| 256 | hopper_inspired | 64 | 3.649e-02 | 6.343e-05 | 5.928e-05 | 3.650e-02 | 1.562e-02 |
| 256 | hopper_inspired | 128 | 3.649e-02 | 9.941e-05 | 1.080e-04 | 3.650e-02 | 7.812e-03 |
| 256 | hopper_inspired | 256 | 3.649e-02 | 1.906e-04 | 2.510e-04 | 3.651e-02 | 3.906e-03 |
| 256 | hopper_inspired | - | 3.649e-02 | 1.906e-04 | 2.510e-04 | 3.651e-02 | 3.906e-03 |
| 1024 | fp64 | - | 3.916e-02 | 0.000e+00 | 0.000e+00 | 3.916e-02 | 0.000e+00 |
| 1024 | hopper_inspired | 16 | 3.916e-02 | 4.039e-05 | 3.912e-05 | 3.916e-02 | 6.250e-02 |
| 1024 | hopper_inspired | 32 | 3.916e-02 | 5.099e-05 | 7.405e-05 | 3.916e-02 | 3.125e-02 |
| 1024 | hopper_inspired | 64 | 3.916e-02 | 6.735e-05 | 7.964e-05 | 3.916e-02 | 1.562e-02 |
| 1024 | hopper_inspired | 128 | 3.916e-02 | 1.020e-04 | 9.995e-05 | 3.916e-02 | 7.812e-03 |
| 1024 | hopper_inspired | 256 | 3.916e-02 | 1.896e-04 | 1.993e-04 | 3.916e-02 | 3.906e-03 |
| 1024 | hopper_inspired | - | 3.916e-02 | 7.652e-04 | 9.619e-04 | 3.916e-02 | 9.766e-04 |
| 4096 | fp64 | - | 3.599e-02 | 0.000e+00 | 0.000e+00 | 3.599e-02 | 0.000e+00 |
| 4096 | hopper_inspired | 16 | 3.599e-02 | 3.755e-05 | 5.055e-05 | 3.599e-02 | 6.250e-02 |
| 4096 | hopper_inspired | 32 | 3.599e-02 | 4.712e-05 | 5.525e-05 | 3.599e-02 | 3.125e-02 |
| 4096 | hopper_inspired | 64 | 3.599e-02 | 6.282e-05 | 7.460e-05 | 3.599e-02 | 1.562e-02 |
| 4096 | hopper_inspired | 128 | 3.599e-02 | 1.008e-04 | 1.179e-04 | 3.599e-02 | 7.812e-03 |
| 4096 | hopper_inspired | 256 | 3.599e-02 | 1.841e-04 | 1.805e-04 | 3.599e-02 | 3.906e-03 |
| 4096 | hopper_inspired | - | 3.599e-02 | 3.049e-03 | 3.147e-03 | 3.611e-02 | 2.441e-04 |

### S1b. Sensitivity to unstated details of the source

Same operands as S1. The DeepSeek-V3 text says products are truncated but not in which direction (toward zero, or toward minus infinity as a two's-complement right shift would), and does not say whether the running accumulator takes part in the 32-product alignment. Rows below vary those two assumptions; S1 uses toward-zero, not aligned.

| k | accumulator | promotion_interval | accum_rel_l2 | accum_max_norm_rel |
| --- | --- | --- | --- | --- |
| 256 | hopper_inspired_floor | 128 | 2.037e-04 | 1.466e-04 |
| 256 | hopper_inspired_toward_zero_aligned_acc | 128 | 1.147e-04 | 1.466e-04 |
| 256 | hopper_inspired_floor_aligned_acc | 128 | 4.812e-04 | 5.327e-04 |
| 256 | hopper_inspired_floor | - | 2.695e-04 | 3.010e-04 |
| 256 | hopper_inspired_toward_zero_aligned_acc | - | 2.023e-04 | 3.103e-04 |
| 256 | hopper_inspired_floor_aligned_acc | - | 1.042e-03 | 1.429e-03 |
| 1024 | hopper_inspired_floor | 128 | 3.934e-04 | 1.914e-04 |
| 1024 | hopper_inspired_toward_zero_aligned_acc | 128 | 1.334e-04 | 1.860e-04 |
| 1024 | hopper_inspired_floor_aligned_acc | 128 | 8.896e-04 | 7.796e-04 |
| 1024 | hopper_inspired_floor | - | 9.549e-04 | 9.499e-04 |
| 1024 | hopper_inspired_toward_zero_aligned_acc | - | 5.479e-04 | 1.177e-03 |
| 1024 | hopper_inspired_floor_aligned_acc | - | 6.692e-03 | 9.912e-03 |
| 4096 | hopper_inspired_floor | 128 | 7.284e-04 | 3.124e-04 |
| 4096 | hopper_inspired_toward_zero_aligned_acc | 128 | 1.158e-04 | 1.353e-04 |
| 4096 | hopper_inspired_floor_aligned_acc | 128 | 1.561e-03 | 8.281e-04 |
| 4096 | hopper_inspired_floor | - | 3.509e-03 | 3.269e-03 |
| 4096 | hopper_inspired_toward_zero_aligned_acc | - | 1.391e-03 | 3.503e-03 |
| 4096 | hopper_inspired_floor_aligned_acc | - | 3.877e-02 | 4.907e-02 |

## S2. Block scaling: format, block size and outlier channels

K = 1024, FP64 accumulation, so every value is input quantisation error. Outlier channels (5, 300, 301, 777) of the activation are multiplied by the outlier factor (channels 300 and 301 share a block). `standard_format = False` marks block sizes that are not the specified ones (MX: 32, NVFP4: 16): they are research variants, not OCP MX or NVFP4. `operand_a_rel_l2_non_outlier` is the activation error on the other channels only; `operand_a_saturated_fraction` is the share of activation elements clamped to the element maximum by the format's scale rule.

| outlier_factor | format | block_size | standard_format | operand_a_rel_l2 | operand_a_rel_l2_non_outlier | operand_a_saturated_fraction | quant_rel_l2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1.000e+00 | bf16 | - | True | 1.668e-03 | 1.669e-03 | 0.000e+00 | 2.352e-03 |
| 1.000e+00 | fp8_e4m3_tensor | - | True | 2.627e-02 | 2.626e-02 | 0.000e+00 | 3.726e-02 |
| 1.000e+00 | mxfp4 | 16 | False | 1.175e-01 | 1.175e-01 | 4.547e-02 | 1.725e-01 |
| 1.000e+00 | mxfp4 | 32 | True | 1.150e-01 | 1.150e-01 | 2.197e-02 | 1.678e-01 |
| 1.000e+00 | mxfp4 | 64 | False | 1.125e-01 | 1.125e-01 | 5.371e-03 | 1.685e-01 |
| 1.000e+00 | mxfp8_e4m3 | 16 | False | 3.245e-02 | 3.246e-02 | 1.752e-02 | 4.799e-02 |
| 1.000e+00 | mxfp8_e4m3 | 32 | True | 3.014e-02 | 3.016e-02 | 8.545e-03 | 4.498e-02 |
| 1.000e+00 | mxfp8_e4m3 | 64 | False | 2.786e-02 | 2.787e-02 | 1.465e-03 | 4.141e-02 |
| 1.000e+00 | nvfp4 | 16 | True | 9.421e-02 | 9.420e-02 | 3.357e-02 | 1.360e-01 |
| 1.000e+00 | nvfp4 | 32 | False | 1.001e-01 | 1.001e-01 | 1.782e-02 | 1.483e-01 |
| 1.000e+00 | nvfp4 | 64 | False | 1.054e-01 | 1.054e-01 | 8.789e-03 | 1.515e-01 |
| 1.000e+01 | bf16 | - | True | 1.759e-03 | 1.669e-03 | 0.000e+00 | 2.341e-03 |
| 1.000e+01 | fp8_e4m3_tensor | - | True | 2.564e-02 | 2.650e-02 | 0.000e+00 | 3.715e-02 |
| 1.000e+01 | mxfp4 | 16 | False | 1.340e-01 | 1.333e-01 | 4.449e-02 | 1.814e-01 |
| 1.000e+01 | mxfp4 | 32 | True | 1.440e-01 | 1.483e-01 | 2.173e-02 | 1.849e-01 |
| 1.000e+01 | mxfp4 | 64 | False | 1.636e-01 | 1.762e-01 | 5.432e-03 | 2.036e-01 |
| 1.000e+01 | mxfp8_e4m3 | 16 | False | 3.829e-02 | 3.215e-02 | 1.770e-02 | 4.896e-02 |
| 1.000e+01 | mxfp8_e4m3 | 32 | True | 3.705e-02 | 2.988e-02 | 8.911e-03 | 4.710e-02 |
| 1.000e+01 | mxfp8_e4m3 | 64 | False | 3.584e-02 | 2.760e-02 | 1.831e-03 | 4.432e-02 |
| 1.000e+01 | nvfp4 | 16 | True | 9.638e-02 | 1.102e-01 | 3.461e-02 | 1.388e-01 |
| 1.000e+01 | nvfp4 | 32 | False | 1.110e-01 | 1.293e-01 | 1.886e-02 | 1.512e-01 |
| 1.000e+01 | nvfp4 | 64 | False | 1.319e-01 | 1.561e-01 | 9.033e-03 | 1.753e-01 |
| 1.000e+02 | bf16 | - | True | 1.700e-03 | 1.669e-03 | 0.000e+00 | 2.413e-03 |
| 1.000e+02 | fp8_e4m3_tensor | - | True | 2.391e-02 | 2.642e-02 | 0.000e+00 | 3.316e-02 |
| 1.000e+02 | mxfp4 | 16 | False | 1.284e-01 | 2.230e-01 | 4.431e-02 | 1.738e-01 |
| 1.000e+02 | mxfp4 | 32 | True | 1.311e-01 | 2.947e-01 | 2.130e-02 | 1.780e-01 |
| 1.000e+02 | mxfp4 | 64 | False | 1.370e-01 | 4.100e-01 | 5.615e-03 | 1.880e-01 |
| 1.000e+02 | mxfp8_e4m3 | 16 | False | 2.823e-02 | 3.209e-02 | 1.733e-02 | 3.712e-02 |
| 1.000e+02 | mxfp8_e4m3 | 32 | True | 2.819e-02 | 2.982e-02 | 8.484e-03 | 3.671e-02 |
| 1.000e+02 | mxfp8_e4m3 | 64 | False | 2.814e-02 | 2.760e-02 | 1.648e-03 | 3.587e-02 |
| 1.000e+02 | nvfp4 | 16 | True | 6.653e-02 | 2.101e-01 | 3.467e-02 | 1.161e-01 |
| 1.000e+02 | nvfp4 | 32 | False | 7.192e-02 | 2.875e-01 | 1.788e-02 | 1.175e-01 |
| 1.000e+02 | nvfp4 | 64 | False | 8.215e-02 | 4.051e-01 | 9.155e-03 | 1.416e-01 |

## S3. Reduction structure with quantised operands

Same operands within a format (so `quant` is constant per format and outlier factor); BF16 sequential accumulation in K chunks (partial sums then summed in K order) or full K, and an FP32 sequential reference. Any change in `accum` across rows is reduction structure only.

| outlier_factor | format | accumulator | chunk_size | quant_rel_l2 | accum_rel_l2 | total_rel_l2 |
| --- | --- | --- | --- | --- | --- | --- |
| 1.000e+00 | bf16 | bf16_sequential | 8 | 2.351e-03 | 1.381e-02 | 1.399e-02 |
| 1.000e+00 | bf16 | bf16_sequential | 16 | 2.351e-03 | 1.094e-02 | 1.120e-02 |
| 1.000e+00 | bf16 | bf16_sequential | 32 | 2.351e-03 | 9.727e-03 | 1.010e-02 |
| 1.000e+00 | bf16 | bf16_sequential | 64 | 2.351e-03 | 1.104e-02 | 1.137e-02 |
| 1.000e+00 | bf16 | bf16_sequential | 128 | 2.351e-03 | 1.391e-02 | 1.398e-02 |
| 1.000e+00 | bf16 | bf16_sequential | - | 2.351e-03 | 3.539e-02 | 3.546e-02 |
| 1.000e+00 | bf16 | fp32_sequential | - | 2.351e-03 | 2.445e-07 | 2.351e-03 |
| 1.000e+00 | bf16 | bf16_sequential_kahan | - | 2.351e-03 | 2.818e-03 | 3.650e-03 |
| 1.000e+00 | bf16 | bf16_sequential_sr_seed0 | - | 2.351e-03 | 5.180e-02 | 5.194e-02 |
| 1.000e+00 | bf16 | bf16_sequential_sr_seed1 | - | 2.351e-03 | 5.128e-02 | 5.130e-02 |
| 1.000e+00 | bf16 | bf16_sequential_sr_seed2 | - | 2.351e-03 | 5.126e-02 | 5.128e-02 |
| 1.000e+00 | mxfp8_e4m3 | bf16_sequential | 8 | 4.637e-02 | 1.440e-02 | 4.896e-02 |
| 1.000e+00 | mxfp8_e4m3 | bf16_sequential | 16 | 4.637e-02 | 1.069e-02 | 4.763e-02 |
| 1.000e+00 | mxfp8_e4m3 | bf16_sequential | 32 | 4.637e-02 | 9.516e-03 | 4.754e-02 |
| 1.000e+00 | mxfp8_e4m3 | bf16_sequential | 64 | 4.637e-02 | 1.067e-02 | 4.759e-02 |
| 1.000e+00 | mxfp8_e4m3 | bf16_sequential | 128 | 4.637e-02 | 1.374e-02 | 4.850e-02 |
| 1.000e+00 | mxfp8_e4m3 | bf16_sequential | - | 4.637e-02 | 3.803e-02 | 5.994e-02 |
| 1.000e+00 | mxfp8_e4m3 | fp32_sequential | - | 4.637e-02 | 4.379e-08 | 4.637e-02 |
| 1.000e+00 | mxfp8_e4m3 | bf16_sequential_kahan | - | 4.637e-02 | 2.296e-03 | 4.647e-02 |
| 1.000e+00 | mxfp8_e4m3 | bf16_sequential_sr_seed0 | - | 4.637e-02 | 4.942e-02 | 6.698e-02 |
| 1.000e+00 | mxfp8_e4m3 | bf16_sequential_sr_seed1 | - | 4.637e-02 | 4.890e-02 | 6.604e-02 |
| 1.000e+00 | mxfp8_e4m3 | bf16_sequential_sr_seed2 | - | 4.637e-02 | 5.119e-02 | 6.972e-02 |
| 1.000e+00 | mxfp4 | bf16_sequential | 8 | 1.683e-01 | 1.395e-02 | 1.695e-01 |
| 1.000e+00 | mxfp4 | bf16_sequential | 16 | 1.683e-01 | 9.649e-03 | 1.687e-01 |
| 1.000e+00 | mxfp4 | bf16_sequential | 32 | 1.683e-01 | 7.292e-03 | 1.683e-01 |
| 1.000e+00 | mxfp4 | bf16_sequential | 64 | 1.683e-01 | 6.364e-03 | 1.684e-01 |
| 1.000e+00 | mxfp4 | bf16_sequential | 128 | 1.683e-01 | 7.953e-03 | 1.687e-01 |
| 1.000e+00 | mxfp4 | bf16_sequential | - | 1.683e-01 | 3.061e-02 | 1.701e-01 |
| 1.000e+00 | mxfp4 | fp32_sequential | - | 1.683e-01 | 0.000e+00 | 1.683e-01 |
| 1.000e+00 | mxfp4 | bf16_sequential_kahan | - | 1.683e-01 | 1.782e-03 | 1.683e-01 |
| 1.000e+00 | mxfp4 | bf16_sequential_sr_seed0 | - | 1.683e-01 | 3.412e-02 | 1.717e-01 |
| 1.000e+00 | mxfp4 | bf16_sequential_sr_seed1 | - | 1.683e-01 | 3.613e-02 | 1.717e-01 |
| 1.000e+00 | mxfp4 | bf16_sequential_sr_seed2 | - | 1.683e-01 | 3.539e-02 | 1.726e-01 |
| 1.000e+02 | bf16 | bf16_sequential | 8 | 2.227e-03 | 1.494e-02 | 1.493e-02 |
| 1.000e+02 | bf16 | bf16_sequential | 16 | 2.227e-03 | 1.106e-02 | 1.132e-02 |
| 1.000e+02 | bf16 | bf16_sequential | 32 | 2.227e-03 | 9.528e-03 | 9.796e-03 |
| 1.000e+02 | bf16 | bf16_sequential | 64 | 2.227e-03 | 1.101e-02 | 1.135e-02 |
| 1.000e+02 | bf16 | bf16_sequential | 128 | 2.227e-03 | 1.507e-02 | 1.529e-02 |
| 1.000e+02 | bf16 | bf16_sequential | - | 2.227e-03 | 3.277e-02 | 3.290e-02 |
| 1.000e+02 | bf16 | fp32_sequential | - | 2.227e-03 | 6.023e-07 | 2.228e-03 |
| 1.000e+02 | bf16 | bf16_sequential_kahan | - | 2.227e-03 | 2.809e-03 | 3.538e-03 |
| 1.000e+02 | bf16 | bf16_sequential_sr_seed0 | - | 2.227e-03 | 5.041e-02 | 5.067e-02 |
| 1.000e+02 | bf16 | bf16_sequential_sr_seed1 | - | 2.227e-03 | 4.925e-02 | 4.931e-02 |
| 1.000e+02 | bf16 | bf16_sequential_sr_seed2 | - | 2.227e-03 | 5.084e-02 | 5.075e-02 |
| 1.000e+02 | mxfp8_e4m3 | bf16_sequential | 8 | 5.217e-02 | 1.481e-02 | 5.329e-02 |
| 1.000e+02 | mxfp8_e4m3 | bf16_sequential | 16 | 5.217e-02 | 1.039e-02 | 5.268e-02 |
| 1.000e+02 | mxfp8_e4m3 | bf16_sequential | 32 | 5.217e-02 | 9.563e-03 | 5.267e-02 |
| 1.000e+02 | mxfp8_e4m3 | bf16_sequential | 64 | 5.217e-02 | 1.018e-02 | 5.302e-02 |
| 1.000e+02 | mxfp8_e4m3 | bf16_sequential | 128 | 5.217e-02 | 1.474e-02 | 5.453e-02 |
| 1.000e+02 | mxfp8_e4m3 | bf16_sequential | - | 5.217e-02 | 3.323e-02 | 6.356e-02 |
| 1.000e+02 | mxfp8_e4m3 | fp32_sequential | - | 5.217e-02 | 7.343e-08 | 5.217e-02 |
| 1.000e+02 | mxfp8_e4m3 | bf16_sequential_kahan | - | 5.217e-02 | 2.236e-03 | 5.219e-02 |
| 1.000e+02 | mxfp8_e4m3 | bf16_sequential_sr_seed0 | - | 5.217e-02 | 4.932e-02 | 7.214e-02 |
| 1.000e+02 | mxfp8_e4m3 | bf16_sequential_sr_seed1 | - | 5.217e-02 | 4.917e-02 | 7.090e-02 |
| 1.000e+02 | mxfp8_e4m3 | bf16_sequential_sr_seed2 | - | 5.217e-02 | 5.202e-02 | 7.489e-02 |
| 1.000e+02 | mxfp4 | bf16_sequential | 8 | 1.719e-01 | 1.412e-02 | 1.724e-01 |
| 1.000e+02 | mxfp4 | bf16_sequential | 16 | 1.719e-01 | 1.001e-02 | 1.723e-01 |
| 1.000e+02 | mxfp4 | bf16_sequential | 32 | 1.719e-01 | 7.094e-03 | 1.718e-01 |
| 1.000e+02 | mxfp4 | bf16_sequential | 64 | 1.719e-01 | 8.297e-03 | 1.724e-01 |
| 1.000e+02 | mxfp4 | bf16_sequential | 128 | 1.719e-01 | 1.449e-02 | 1.736e-01 |
| 1.000e+02 | mxfp4 | bf16_sequential | - | 1.719e-01 | 3.340e-02 | 1.767e-01 |
| 1.000e+02 | mxfp4 | fp32_sequential | - | 1.719e-01 | 0.000e+00 | 1.719e-01 |
| 1.000e+02 | mxfp4 | bf16_sequential_kahan | - | 1.719e-01 | 2.233e-03 | 1.718e-01 |
| 1.000e+02 | mxfp4 | bf16_sequential_sr_seed0 | - | 1.719e-01 | 4.710e-02 | 1.751e-01 |
| 1.000e+02 | mxfp4 | bf16_sequential_sr_seed1 | - | 1.719e-01 | 4.926e-02 | 1.783e-01 |
| 1.000e+02 | mxfp4 | bf16_sequential_sr_seed2 | - | 1.719e-01 | 4.440e-02 | 1.754e-01 |

## Limitations

- Synthetic Gaussian data with planted channel outliers; real activations are studied at model level (`results/arithmetic_impact/`).
- The Hopper-inspired model follows one published description; group alignment details, accumulator participation in alignment and truncation direction are assumptions (see docs/methods/arithmetic-formats.md).
- Non-standard block sizes are labelled and are not MX or NVFP4.
- No simulated cycles or measured runtime are reported; promotion counts are analytical.

## Reproduction

```bash
python scripts/run_arithmetic_study.py --output-root systolic-drift-results/rerun/arithmetic_study
```
