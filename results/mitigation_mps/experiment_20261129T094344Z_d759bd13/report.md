# SystolicDrift mitigation report: `20261129T094344Z_d759bd13`

Selective precision, reduction schedules and weight formats compared on accuracy against analytical arithmetic cost. Every emulated result is software emulation on `mps`; nothing here is a hardware measurement.

## 1. Validity checks

- Baseline run-to-run determinism, calibration (tolerance 0): **PASS**.
- Baseline run-to-run determinism, held-out (tolerance 0): **PASS**.
- Plan control (all 210 scope projections hooked at once, original outputs replayed; bitwise vs baseline): **PASS**.
- Plan repeatability (first plan re-run with fresh hooks, tolerance 0): **PASS**.
- Hidden states before the first emulated layer bitwise unchanged in every plan and profile: **PASS**.

## 2. Setup

- Model: `HuggingFaceTB/SmolLM2-135M` (revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`), 30 layers, dtype `float32`, attention `sdpa`.
- Backend: `mps`, torch 2.15.0, transformers 5.24.1, numpy 2.5.5, Python 3.12.15, macOS-27.2.1-arm64-arm-64bit, 4 threads, deterministic algorithms True.
- Calibration: 4 prompts, 80 teacher-forced positions. Held-out: 4 prompts, 81 positions (no shared prompt id or text hash; dropped as overlapping: ['factual_capitals', 'code_fibonacci', 'science_boiling', 'narrative_village']). Batch size 1, no padding, no KV cache, max_seq_len 32.
- Scope: 210 of 210 decoder projections replaced in every plan (full decoder coverage). Not emulated: attention score/value products, norms, embeddings, LM head, and any decoder projection outside the scope run in the baseline backend.
- Behavioural reference: baseline: unmodified model forward pass on mps in float32 (not mathematically exact).
- Error budgets (declared before the run): `loose` mean KL <= 0.01, flip rate <= 0.05; `moderate` mean KL <= 0.001, flip rate <= 0.025; `strict` mean KL <= 0.0001, flip rate <= 0.
- Emulation noise floor (`fp32_fp64acc` in every scope projection): mean KL 8.980e-11 calibration, 9.145e-11 held-out. Plans near this value are indistinguishable from the baseline backend.

## 3. Cost model (analytical, not cycles or time)

`acc add bits/MAC`: every accumulator addition weighted by the significand width it is performed in (BF16 8, FP32 24, FP64 53, Hopper-inspired inner adds 14, each FP32 promotion 24), divided by MACs. `state bits/output`: accumulator register bits per output in a streaming realisation (Kahan and chunked reduction hold two registers). `weight bits/param`: weight storage including block and tensor scales. These are first-order proxies (systolic_drift.cost); a frontier on them identifies configurations worth validating, not hardware-optimal ones.

## 4. Family `bf16-accumulation`

BF16 operands in every projection; only the accumulator changes: BF16 sequential (cheapest), BF16 in 16-element K chunks, BF16 with Kahan compensation, FP32, and FP64 (the BF16-operand accuracy floor). Selective sweeps upgrade the most sensitive projections to FP32 accumulation, from a sequential or a chunked BF16 base.

Calibration prompts. **F** = on the (primary cost, mean KL) Pareto frontier. `accum` / `quant` are medians over units of local relative L2 error.

| plan | kind | acc add bits per mac | acc state bits per output | upgraded MAC frac | accum (med) | quant (med) | logit rel L2 | KL mean | KL max | flips |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **F** `uniform.bf16_bf16acc_seq_rne` | uniform | 8.000 | 16.000 | 0.000 | 2.698e-02 | 1.450e-03 | 1.696e-01 | 1.759e-01 | 5.063e+00 | 8/80 |
| `reverse.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.least4` | reverse_control | 8.100 | 16.119 | 0.006 | 2.691e-02 | 1.431e-03 | 1.770e-01 | 1.854e-01 | 5.336e+00 | 8/80 |
| **F** `selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most1` | selective | 8.133 | 16.059 | 0.008 | 2.697e-02 | 1.450e-03 | 1.407e-01 | 1.243e-01 | 5.029e+00 | 8/80 |
| `selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most2` | selective | 8.267 | 16.217 | 0.017 | 2.696e-02 | 1.450e-03 | 1.946e-01 | 2.160e-01 | 9.057e+00 | 7/80 |
| `reverse.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.least16` | reverse_control | 8.467 | 16.553 | 0.029 | 2.650e-02 | 1.423e-03 | 1.713e-01 | 1.649e-01 | 5.436e+00 | 6/80 |
| **F** `uniform.bf16_bf16acc_chunk16_rne` | uniform | 8.500 | 32.000 | 0.000 | 8.590e-03 | 1.444e-03 | 9.496e-02 | 1.960e-02 | 6.567e-01 | 3/80 |
| `selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most4` | selective | 8.533 | 16.533 | 0.033 | 2.675e-02 | 1.453e-03 | 1.153e-01 | 5.537e-02 | 1.239e+00 | 9/80 |
| **F** `selective.bf16_bf16acc_chunk16_rne+bf16_fp32acc_seq_rne.most2` | selective | 8.758 | 32.000 | 0.017 | 8.553e-03 | 1.439e-03 | 4.292e-02 | 5.638e-03 | 1.059e-01 | 1/80 |
| `selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most8` | selective | 9.067 | 16.968 | 0.067 | 2.659e-02 | 1.437e-03 | 9.498e-02 | 2.588e-02 | 6.156e-01 | 6/80 |
| **F** `selective.bf16_bf16acc_chunk16_rne+bf16_fp32acc_seq_rne.most8` | selective | 9.533 | 32.000 | 0.067 | 8.586e-03 | 1.443e-03 | 3.644e-02 | 2.572e-03 | 3.720e-02 | 0/80 |
| `selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most16` | selective | 10.133 | 17.738 | 0.133 | 2.669e-02 | 1.441e-03 | 5.435e-02 | 1.136e-02 | 8.024e-02 | 3/80 |
| `reverse.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.least64` | reverse_control | 10.200 | 18.607 | 0.138 | 2.472e-02 | 1.434e-03 | 1.720e-01 | 1.593e-01 | 7.241e+00 | 8/80 |
| `selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most32` | selective | 11.983 | 19.437 | 0.249 | 2.638e-02 | 1.435e-03 | 5.744e-02 | 6.042e-03 | 2.702e-02 | 4/80 |
| **F** `selective.bf16_bf16acc_chunk16_rne+bf16_fp32acc_seq_rne.most32` | selective | 12.165 | 32.000 | 0.236 | 8.249e-03 | 1.452e-03 | 1.891e-02 | 1.277e-03 | 1.321e-02 | 0/80 |
| `selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most64` | selective | 15.017 | 21.748 | 0.439 | 2.442e-02 | 1.435e-03 | 4.119e-02 | 5.732e-03 | 5.676e-02 | 1/80 |
| `selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most128` | selective | 20.333 | 27.654 | 0.771 | 4.141e-07 | 1.459e-03 | 2.420e-02 | 1.452e-03 | 1.791e-02 | 1/80 |
| **F** `uniform.bf16_fp32acc_seq_rne` | uniform | 24.000 | 32.000 | 0.000 | 2.154e-07 | 1.446e-03 | 8.476e-03 | 1.888e-04 | 4.065e-03 | 0/80 |
| `uniform.bf16_bf16acc_seq_kahan` | uniform | 32.000 | 32.000 | 0.000 | 2.626e-03 | 1.437e-03 | 3.122e-02 | 2.126e-03 | 6.036e-02 | 1/80 |
| `uniform.bf16_fp64acc` | uniform | 53.000 | 64.000 | 0.000 | 0.000e+00 | 1.438e-03 | 1.106e-02 | 3.881e-04 | 1.881e-02 | 0/80 |

Frontier on `acc_state_bits_per_output` instead: `uniform.bf16_bf16acc_seq_rne`, `uniform.bf16_fp32acc_seq_rne`, `selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most1`, `selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most4`, `selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most8`, `selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most16`, `selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most32`, `selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most64`, `selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most128`.

Ranking control: the k most sensitive units upgraded vs the k least sensitive.

| sweep | k | cost (most) | cost (least) | KL mean (most) | KL mean (least) | flips most / least |
| --- | --- | --- | --- | --- | --- | --- |
| `bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne` | 4 | 8.533 | 8.100 | 5.537e-02 | 1.854e-01 | 9 / 8 |
| `bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne` | 16 | 10.133 | 8.467 | 1.136e-02 | 1.649e-01 | 3 / 6 |
| `bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne` | 64 | 15.017 | 10.200 | 5.732e-03 | 1.593e-01 | 1 / 8 |

Most sensitive units for `bf16_bf16acc_seq_rne` (single-unit mean KL): `L29.down_proj` 7.400e-02, `L28.up_proj` 2.486e-02, `L11.gate_proj` 1.771e-02, `L11.up_proj` 7.693e-03, `L9.down_proj` 5.237e-03.

Most sensitive units for `bf16_bf16acc_chunk16_rne` (single-unit mean KL): `L9.down_proj` 3.348e-03, `L29.down_proj` 2.132e-03, `L28.up_proj` 1.169e-03, `L2.down_proj` 7.735e-04, `L28.down_proj` 6.605e-04.

## 5. Family `fp8-promotion`

Per-tensor-scaled FP8 E4M3 operands in every projection; Hopper-inspired 14-bit accumulation (paper-derived emulator, not hardware) with FP32 promotion every N_C products, versus FP64 accumulation (the FP8-operand accuracy floor). The selective sweep adds promotion every 128 products to the most sensitive projections.

Calibration prompts. **F** = on the (primary cost, mean KL) Pareto frontier. `accum` / `quant` are medians over units of local relative L2 error.

| plan | kind | acc add bits per mac | promotion fp32 adds per mac | upgraded MAC frac | accum (med) | quant (med) | logit rel L2 | KL mean | KL max | flips |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **F** `uniform.fp8t_hopper_ncinf` | uniform | 14.035 | 0.001 | 0.000 | 4.211e-04 | 3.197e-02 | 1.347e-01 | 8.964e-02 | 1.739e+00 | 7/80 |
| **F** `selective.fp8t_hopper_ncinf+fp8t_hopper_nc128.most4` | selective | 14.041 | 0.002 | 0.033 | 4.203e-04 | 3.210e-02 | 1.481e-01 | 8.374e-02 | 1.528e+00 | 5/80 |
| **F** `selective.fp8t_hopper_ncinf+fp8t_hopper_nc128.most16` | selective | 14.057 | 0.002 | 0.128 | 4.190e-04 | 3.234e-02 | 1.208e-01 | 7.741e-02 | 1.382e+00 | 10/80 |
| `selective.fp8t_hopper_ncinf+fp8t_hopper_nc128.most64` | selective | 14.106 | 0.004 | 0.422 | 4.132e-04 | 3.208e-02 | 1.372e-01 | 8.549e-02 | 1.744e+00 | 8/80 |
| **F** `uniform.fp8t_hopper_nc128` | uniform | 14.203 | 0.008 | 0.000 | 1.108e-04 | 3.205e-02 | 1.379e-01 | 7.715e-02 | 1.420e+00 | 10/80 |
| `uniform.fp8t_hopper_nc32` | uniform | 14.750 | 0.031 | 0.000 | 7.284e-05 | 3.205e-02 | 1.379e-01 | 8.242e-02 | 1.397e+00 | 9/80 |
| `uniform.fp8t_fp64acc` | uniform | 53.000 | 0.000 | 0.000 | 0.000e+00 | 3.203e-02 | 1.407e-01 | 8.884e-02 | 1.967e+00 | 7/80 |

Frontier on `promotion_fp32_adds_per_mac` instead: `uniform.fp8t_hopper_nc128`, `uniform.fp8t_fp64acc`, `selective.fp8t_hopper_ncinf+fp8t_hopper_nc128.most4`, `selective.fp8t_hopper_ncinf+fp8t_hopper_nc128.most16`.

Most sensitive units for `fp8t_hopper_ncinf` (single-unit mean KL): `L11.down_proj` 3.359e-02, `L29.up_proj` 1.190e-02, `L28.down_proj` 1.028e-02, `L29.down_proj` 9.167e-03, `L2.down_proj` 7.380e-03.

## 6. Family `weight-format`

BF16 activations and FP64 accumulation in every projection; only the weight format changes (MXFP4, NVFP4, MXFP8 E4M3, BF16). The selective sweep keeps the most sensitive projections' weights in MXFP8 and the rest in MXFP4 (mixed-precision weight quantisation). Cost axis: weight storage bits per parameter, including scales.

Calibration prompts. **F** = on the (primary cost, mean KL) Pareto frontier. `accum` / `quant` are medians over units of local relative L2 error.

| plan | kind | weight bits per param | upgraded MAC frac | accum (med) | quant (med) | logit rel L2 | KL mean | KL max | flips |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **F** `uniform.a16_wmxfp4_fp64acc` | uniform | 4.250 | 0.000 | 0.000e+00 | 1.095e-01 | 6.646e-01 | 9.447e-01 | 1.004e+01 | 25/80 |
| **F** `selective.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.most1` | selective | 4.283 | 0.008 | 0.000e+00 | 1.092e-01 | 6.608e-01 | 9.315e-01 | 9.933e+00 | 24/80 |
| **F** `reverse.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.least4` | reverse_control | 4.292 | 0.010 | 0.000e+00 | 1.093e-01 | 6.643e-01 | 9.259e-01 | 1.003e+01 | 25/80 |
| **F** `selective.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.most2` | selective | 4.317 | 0.017 | 0.000e+00 | 1.085e-01 | 4.980e-01 | 7.470e-01 | 1.322e+01 | 29/80 |
| **F** `selective.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.most4` | selective | 4.383 | 0.033 | 0.000e+00 | 1.077e-01 | 4.216e-01 | 6.309e-01 | 6.283e+00 | 25/80 |
| `reverse.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.least16` | reverse_control | 4.408 | 0.040 | 0.000e+00 | 1.080e-01 | 6.711e-01 | 9.328e-01 | 9.997e+00 | 24/80 |
| **F** `uniform.a16_wnvfp4_fp64acc` | uniform | 4.500 | 0.000 | 0.000e+00 | 8.208e-02 | 4.787e-01 | 5.311e-01 | 1.109e+01 | 14/80 |
| **F** `selective.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.most8` | selective | 4.517 | 0.067 | 0.000e+00 | 1.072e-01 | 4.298e-01 | 4.853e-01 | 7.715e+00 | 23/80 |
| **F** `selective.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.most16` | selective | 4.763 | 0.128 | 0.000e+00 | 1.060e-01 | 2.985e-01 | 3.416e-01 | 3.979e+00 | 20/80 |
| `reverse.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.least64` | reverse_control | 5.046 | 0.199 | 0.000e+00 | 9.800e-02 | 6.436e-01 | 8.969e-01 | 1.000e+01 | 25/80 |
| `selective.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.most32` | selective | 5.088 | 0.209 | 0.000e+00 | 1.004e-01 | 2.444e-01 | 3.508e-01 | 6.450e+00 | 14/80 |
| **F** `selective.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.most64` | selective | 5.867 | 0.404 | 0.000e+00 | 9.483e-02 | 2.593e-01 | 2.765e-01 | 4.485e+00 | 11/80 |
| **F** `uniform.a16_wmxfp8_fp64acc` | uniform | 8.250 | 0.000 | 0.000e+00 | 2.764e-02 | 1.756e-01 | 1.865e-01 | 4.976e+00 | 10/80 |
| **F** `uniform.a16_wbf16_fp64acc` | uniform | 16.000 | 0.000 | 0.000e+00 | 1.438e-03 | 1.106e-02 | 3.881e-04 | 1.881e-02 | 0/80 |

Ranking control: the k most sensitive units upgraded vs the k least sensitive.

| sweep | k | cost (most) | cost (least) | KL mean (most) | KL mean (least) | flips most / least |
| --- | --- | --- | --- | --- | --- | --- |
| `a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc` | 4 | 4.383 | 4.292 | 6.309e-01 | 9.259e-01 | 25 / 25 |
| `a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc` | 16 | 4.763 | 4.408 | 3.416e-01 | 9.328e-01 | 20 / 24 |
| `a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc` | 64 | 5.867 | 5.046 | 2.765e-01 | 8.969e-01 | 11 / 25 |

Most sensitive units for `a16_wmxfp4_fp64acc` (single-unit mean KL): `L29.up_proj` 7.383e-01, `L2.down_proj` 5.997e-01, `L29.down_proj` 3.947e-01, `L9.down_proj` 2.966e-01, `L11.down_proj` 2.683e-01.

## 7. Budget selections and held-out validation

Cheapest *evaluated* plan meeting each budget on the calibration prompts (primary cost axis of the family), then re-run on the held-out prompts. Not a global optimum.

| family | budget | selected plan | cost | KL mean (cal) | flip rate (cal) | KL mean (held-out) | flip rate (held-out) | held-out meets budget |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bf16-accumulation | loose | `selective.bf16_bf16acc_chunk16_rne+bf16_fp32acc_seq_rne.most2` | 8.758 | 5.638e-03 | 0.0125 | 7.924e-03 | 0.0370 | yes |
| bf16-accumulation | moderate | `uniform.bf16_fp32acc_seq_rne` | 24.000 | 1.888e-04 | 0.0000 | 4.123e-04 | 0.0123 | yes |
| bf16-accumulation | strict | none satisfies | n/a | n/a | n/a | n/a | n/a | n/a |
| fp8-promotion | loose | none satisfies | n/a | n/a | n/a | n/a | n/a | n/a |
| fp8-promotion | moderate | none satisfies | n/a | n/a | n/a | n/a | n/a | n/a |
| fp8-promotion | strict | none satisfies | n/a | n/a | n/a | n/a | n/a | n/a |
| weight-format | loose | `uniform.a16_wbf16_fp64acc` | 16.000 | 3.881e-04 | 0.0000 | 2.438e-04 | 0.0000 | yes |
| weight-format | moderate | `uniform.a16_wbf16_fp64acc` | 16.000 | 3.881e-04 | 0.0000 | 2.438e-04 | 0.0000 | yes |
| weight-format | strict | none satisfies | n/a | n/a | n/a | n/a | n/a | n/a |

## 8. Measured wall-clock time (kept separate)

Measured on `mps`. `emulator` is the NumPy emulation of every scope projection; `forward` is the hooked model forward pass, which contains the emulator time. No strategy here executes natively on this machine, so these numbers describe the research tool, not the cost of the strategy on hardware. They are not gated in CI.

| plan | prompt set | emulator (s) | forward (s) | plan total (s) |
| --- | --- | --- | --- | --- |
| `reference.uniform.fp32_fp64acc` | calibration | 0.37 | 1.97 | 2.33 |
| `bf16-accumulation.uniform.bf16_bf16acc_seq_rne` | calibration | 21.64 | 23.85 | 24.21 |
| `bf16-accumulation.uniform.bf16_bf16acc_chunk16_rne` | calibration | 22.18 | 24.38 | 24.70 |
| `bf16-accumulation.uniform.bf16_bf16acc_seq_kahan` | calibration | 47.79 | 50.01 | 50.34 |
| `bf16-accumulation.uniform.bf16_fp32acc_seq_rne` | calibration | 6.11 | 8.25 | 8.59 |
| `bf16-accumulation.uniform.bf16_fp64acc` | calibration | 0.67 | 2.72 | 3.06 |
| `bf16-accumulation.selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most1` | calibration | 21.34 | 23.54 | 23.87 |
| `bf16-accumulation.selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most2` | calibration | 21.25 | 23.44 | 23.77 |
| `bf16-accumulation.selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most4` | calibration | 21.05 | 23.22 | 23.55 |
| `bf16-accumulation.selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most8` | calibration | 20.55 | 22.74 | 23.08 |
| `bf16-accumulation.selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most16` | calibration | 19.51 | 21.69 | 22.02 |
| `bf16-accumulation.selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most32` | calibration | 17.85 | 20.03 | 20.37 |
| `bf16-accumulation.selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most64` | calibration | 14.86 | 17.02 | 17.37 |
| `bf16-accumulation.selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most128` | calibration | 10.00 | 12.17 | 12.51 |
| `bf16-accumulation.reverse.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.least4` | calibration | 21.33 | 23.52 | 23.85 |
| `bf16-accumulation.reverse.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.least16` | calibration | 20.88 | 23.06 | 23.39 |
| `bf16-accumulation.reverse.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.least64` | calibration | 18.83 | 21.00 | 21.34 |
| `bf16-accumulation.selective.bf16_bf16acc_chunk16_rne+bf16_fp32acc_seq_rne.most2` | calibration | 21.93 | 24.14 | 24.48 |
| `bf16-accumulation.selective.bf16_bf16acc_chunk16_rne+bf16_fp32acc_seq_rne.most8` | calibration | 21.08 | 23.30 | 23.64 |
| `bf16-accumulation.selective.bf16_bf16acc_chunk16_rne+bf16_fp32acc_seq_rne.most32` | calibration | 18.52 | 20.71 | 21.05 |
| `bf16-accumulation.uniform.bf16_bf16acc_seq_rne` | holdout | 21.64 | 23.82 | 24.15 |
| `bf16-accumulation.uniform.bf16_bf16acc_chunk16_rne` | holdout | 22.30 | 24.51 | 24.84 |
| `bf16-accumulation.uniform.bf16_fp32acc_seq_rne` | holdout | 6.17 | 8.31 | 8.64 |
| `bf16-accumulation.selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most1` | holdout | 21.49 | 23.67 | 24.00 |
| `bf16-accumulation.selective.bf16_bf16acc_chunk16_rne+bf16_fp32acc_seq_rne.most2` | holdout | 22.01 | 24.23 | 24.56 |
| `bf16-accumulation.selective.bf16_bf16acc_chunk16_rne+bf16_fp32acc_seq_rne.most8` | holdout | 21.30 | 23.52 | 23.87 |
| `bf16-accumulation.selective.bf16_bf16acc_chunk16_rne+bf16_fp32acc_seq_rne.most32` | holdout | 18.60 | 20.81 | 21.14 |
| `fp8-promotion.uniform.fp8t_hopper_ncinf` | calibration | 22.70 | 27.47 | 27.82 |
| `fp8-promotion.uniform.fp8t_hopper_nc128` | calibration | 22.61 | 27.36 | 27.78 |
| `fp8-promotion.uniform.fp8t_hopper_nc32` | calibration | 22.87 | 27.64 | 27.99 |
| `fp8-promotion.uniform.fp8t_fp64acc` | calibration | 3.10 | 7.72 | 8.06 |
| `fp8-promotion.selective.fp8t_hopper_ncinf+fp8t_hopper_nc128.most4` | calibration | 22.64 | 27.39 | 27.72 |
| `fp8-promotion.selective.fp8t_hopper_ncinf+fp8t_hopper_nc128.most16` | calibration | 22.50 | 27.24 | 27.58 |
| `fp8-promotion.selective.fp8t_hopper_ncinf+fp8t_hopper_nc128.most64` | calibration | 22.51 | 27.25 | 27.59 |
| `fp8-promotion.uniform.fp8t_hopper_ncinf` | holdout | 22.74 | 27.49 | 27.82 |
| `fp8-promotion.uniform.fp8t_hopper_nc128` | holdout | 22.97 | 27.69 | 28.05 |
| `fp8-promotion.selective.fp8t_hopper_ncinf+fp8t_hopper_nc128.most4` | holdout | 22.76 | 27.51 | 27.84 |
| `fp8-promotion.selective.fp8t_hopper_ncinf+fp8t_hopper_nc128.most16` | holdout | 22.76 | 27.51 | 27.85 |
| `weight-format.uniform.a16_wmxfp4_fp64acc` | calibration | 17.54 | 36.73 | 37.09 |
| `weight-format.uniform.a16_wnvfp4_fp64acc` | calibration | 16.79 | 35.20 | 35.56 |
| `weight-format.uniform.a16_wmxfp8_fp64acc` | calibration | 8.11 | 17.92 | 18.25 |
| `weight-format.uniform.a16_wbf16_fp64acc` | calibration | 0.66 | 2.73 | 3.06 |
| `weight-format.selective.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.most1` | calibration | 17.44 | 36.58 | 36.91 |
| `weight-format.selective.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.most2` | calibration | 17.30 | 36.35 | 36.68 |
| `weight-format.selective.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.most4` | calibration | 17.26 | 36.15 | 36.49 |
| `weight-format.selective.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.most8` | calibration | 17.03 | 35.53 | 35.99 |
| `weight-format.selective.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.most16` | calibration | 16.24 | 34.11 | 34.44 |
| `weight-format.selective.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.most32` | calibration | 15.51 | 32.38 | 32.72 |
| `weight-format.selective.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.most64` | calibration | 13.66 | 28.97 | 29.31 |
| `weight-format.reverse.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.least4` | calibration | 17.34 | 36.45 | 36.78 |
| `weight-format.reverse.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.least16` | calibration | 17.08 | 35.92 | 36.24 |
| `weight-format.reverse.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.least64` | calibration | 15.64 | 32.98 | 33.32 |
| `weight-format.uniform.a16_wmxfp4_fp64acc` | holdout | 17.45 | 36.61 | 36.94 |
| `weight-format.uniform.a16_wnvfp4_fp64acc` | holdout | 16.67 | 35.02 | 35.34 |
| `weight-format.uniform.a16_wmxfp8_fp64acc` | holdout | 8.11 | 17.89 | 18.22 |
| `weight-format.uniform.a16_wbf16_fp64acc` | holdout | 0.67 | 2.74 | 3.07 |
| `weight-format.selective.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.most1` | holdout | 17.46 | 36.59 | 36.93 |
| `weight-format.selective.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.most2` | holdout | 17.41 | 36.46 | 36.79 |
| `weight-format.selective.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.most4` | holdout | 17.13 | 36.01 | 36.34 |
| `weight-format.selective.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.most8` | holdout | 16.81 | 35.36 | 35.77 |
| `weight-format.selective.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.most16` | holdout | 16.38 | 34.38 | 34.72 |
| `weight-format.selective.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.most64` | holdout | 13.65 | 29.05 | 29.38 |
| `weight-format.reverse.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.least4` | holdout | 17.38 | 36.47 | 36.80 |
| `reference.uniform.fp32_fp64acc` | holdout | 0.37 | 2.02 | 2.37 |

## 9. What was measured, emulated and not tested

- Measured: model forward passes on `mps` in `float32`; wall-clock times.
- Emulated: every scope projection's matmul under the plan's operand format and accumulator (software emulation of published rules; not hardware).
- Analytical: all `cost_*` quantities. No simulated cycles are reported: the idealised systolic cycle model does not depend on accumulator precision and the vectorised accumulator models have no cycle model.
- Not emulated: attention score and value products, softmax, norms, embeddings and the LM head run in the baseline backend.
- Teacher-forced next-token logits only. A small prompt set cannot show that a plan is safe in general; the held-out check tests only that the selection transfers to these other prompts.
- Sensitivity ranking is single-unit; interactions between units are captured only by evaluating the resulting plans end to end.

## 10. Reproduction

Re-run with the configuration in `manifest.json` (model revision, prompt ids, scope, families, budgets, seed).

```bash
python scripts/run_mitigation.py --revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2 --device mps --no-figures --output-root results/mitigation_mps
```
