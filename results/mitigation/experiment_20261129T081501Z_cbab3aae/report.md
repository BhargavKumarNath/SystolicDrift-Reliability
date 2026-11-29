# SystolicDrift mitigation report: `20261129T081501Z_cbab3aae`

Selective precision, reduction schedules and weight formats compared on accuracy against analytical arithmetic cost. Every emulated result is software emulation on `cpu`; nothing here is a hardware measurement.

## 1. Validity checks

- Baseline run-to-run determinism, calibration (tolerance 0): **PASS**.
- Baseline run-to-run determinism, held-out (tolerance 0): **PASS**.
- Plan control (all 210 scope projections hooked at once, original outputs replayed; bitwise vs baseline): **PASS**.
- Plan repeatability (first plan re-run with fresh hooks, tolerance 0): **PASS**.
- Hidden states before the first emulated layer bitwise unchanged in every plan and profile: **PASS**.

## 2. Setup

- Model: `HuggingFaceTB/SmolLM2-135M` (revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`), 30 layers, dtype `float32`, attention `sdpa`.
- Backend: `cpu`, torch 2.15.0, transformers 5.24.1, numpy 2.5.5, Python 3.12.15, macOS-27.2.1-arm64-arm-64bit, 4 threads, deterministic algorithms True.
- Calibration: 4 prompts, 80 teacher-forced positions. Held-out: 4 prompts, 81 positions (no shared prompt id or text hash; dropped as overlapping: ['factual_capitals', 'code_fibonacci', 'science_boiling', 'narrative_village']). Batch size 1, no padding, no KV cache, max_seq_len 32.
- Scope: 210 of 210 decoder projections replaced in every plan (full decoder coverage). Not emulated: attention score/value products, norms, embeddings, LM head, and any decoder projection outside the scope run in the baseline backend.
- Behavioural reference: baseline: unmodified model forward pass on cpu in float32 (not mathematically exact).
- Error budgets (declared before the run): `loose` mean KL <= 0.01, flip rate <= 0.05; `moderate` mean KL <= 0.001, flip rate <= 0.025; `strict` mean KL <= 0.0001, flip rate <= 0.
- Emulation noise floor (`fp32_fp64acc` in every scope projection): mean KL 8.960e-11 calibration, 1.019e-10 held-out. Plans near this value are indistinguishable from the baseline backend.

## 3. Cost model (analytical, not cycles or time)

`acc add bits/MAC`: every accumulator addition weighted by the significand width it is performed in (BF16 8, FP32 24, FP64 53, Hopper-inspired inner adds 14, each FP32 promotion 24), divided by MACs. `state bits/output`: accumulator register bits per output in a streaming realisation (Kahan and chunked reduction hold two registers). `weight bits/param`: weight storage including block and tensor scales. These are first-order proxies (systolic_drift.cost); a frontier on them identifies configurations worth validating, not hardware-optimal ones.

## 4. Family `bf16-accumulation`

BF16 operands in every projection; only the accumulator changes: BF16 sequential (cheapest), BF16 in 16-element K chunks, BF16 with Kahan compensation, FP32, and FP64 (the BF16-operand accuracy floor). Selective sweeps upgrade the most sensitive projections to FP32 accumulation, from a sequential or a chunked BF16 base.

Calibration prompts. **F** = on the (primary cost, mean KL) Pareto frontier. `accum` / `quant` are medians over units of local relative L2 error.

| plan | kind | acc add bits per mac | acc state bits per output | upgraded MAC frac | accum (med) | quant (med) | logit rel L2 | KL mean | KL max | flips |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **F** `uniform.bf16_bf16acc_seq_rne` | uniform | 8.000 | 16.000 | 0.000 | 2.695e-02 | 1.450e-03 | 1.683e-01 | 1.763e-01 | 5.063e+00 | 10/80 |
| `reverse.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.least4` | reverse_control | 8.100 | 16.119 | 0.006 | 2.690e-02 | 1.441e-03 | 1.786e-01 | 1.864e-01 | 5.336e+00 | 6/80 |
| **F** `selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most1` | selective | 8.133 | 16.059 | 0.008 | 2.694e-02 | 1.450e-03 | 1.425e-01 | 1.266e-01 | 5.029e+00 | 12/80 |
| `selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most2` | selective | 8.267 | 16.217 | 0.017 | 2.690e-02 | 1.450e-03 | 1.943e-01 | 2.170e-01 | 9.057e+00 | 9/80 |
| `reverse.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.least16` | reverse_control | 8.467 | 16.553 | 0.029 | 2.658e-02 | 1.431e-03 | 1.812e-01 | 1.671e-01 | 5.320e+00 | 7/80 |
| **F** `uniform.bf16_bf16acc_chunk16_rne` | uniform | 8.500 | 32.000 | 0.000 | 8.555e-03 | 1.444e-03 | 9.723e-02 | 1.918e-02 | 6.567e-01 | 4/80 |
| `selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most4` | selective | 8.533 | 16.533 | 0.033 | 2.686e-02 | 1.447e-03 | 1.186e-01 | 5.645e-02 | 1.239e+00 | 8/80 |
| **F** `selective.bf16_bf16acc_chunk16_rne+bf16_fp32acc_seq_rne.most2` | selective | 8.758 | 32.000 | 0.017 | 8.558e-03 | 1.440e-03 | 4.398e-02 | 5.508e-03 | 1.059e-01 | 1/80 |
| `selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most8` | selective | 9.067 | 16.968 | 0.067 | 2.679e-02 | 1.451e-03 | 9.351e-02 | 1.830e-02 | 1.733e-01 | 4/80 |
| **F** `selective.bf16_bf16acc_chunk16_rne+bf16_fp32acc_seq_rne.most8` | selective | 9.533 | 32.000 | 0.067 | 8.574e-03 | 1.450e-03 | 3.628e-02 | 2.562e-03 | 3.720e-02 | 1/80 |
| `selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most16` | selective | 10.133 | 17.738 | 0.133 | 2.667e-02 | 1.438e-03 | 6.208e-02 | 1.088e-02 | 1.078e-01 | 4/80 |
| `reverse.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.least64` | reverse_control | 10.200 | 18.607 | 0.138 | 2.471e-02 | 1.449e-03 | 1.728e-01 | 1.591e-01 | 7.241e+00 | 8/80 |
| `selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most32` | selective | 11.983 | 19.437 | 0.249 | 2.627e-02 | 1.424e-03 | 5.452e-02 | 7.425e-03 | 9.305e-02 | 2/80 |
| **F** `selective.bf16_bf16acc_chunk16_rne+bf16_fp32acc_seq_rne.most32` | selective | 12.165 | 32.000 | 0.236 | 8.254e-03 | 1.448e-03 | 1.838e-02 | 1.151e-03 | 1.321e-02 | 0/80 |
| `selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most64` | selective | 15.017 | 21.748 | 0.439 | 2.436e-02 | 1.447e-03 | 4.104e-02 | 4.362e-03 | 2.078e-02 | 3/80 |
| `selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most128` | selective | 20.333 | 27.654 | 0.771 | 4.131e-07 | 1.448e-03 | 2.732e-02 | 1.362e-03 | 1.725e-02 | 0/80 |
| **F** `uniform.bf16_fp32acc_seq_rne` | uniform | 24.000 | 32.000 | 0.000 | 2.160e-07 | 1.448e-03 | 9.056e-03 | 1.887e-04 | 4.066e-03 | 0/80 |
| `uniform.bf16_bf16acc_seq_kahan` | uniform | 32.000 | 32.000 | 0.000 | 2.623e-03 | 1.436e-03 | 3.018e-02 | 1.994e-03 | 7.043e-02 | 1/80 |
| `uniform.bf16_fp64acc` | uniform | 53.000 | 64.000 | 0.000 | 0.000e+00 | 1.452e-03 | 1.111e-02 | 4.002e-04 | 1.881e-02 | 0/80 |

Frontier on `acc_state_bits_per_output` instead: `uniform.bf16_bf16acc_seq_rne`, `uniform.bf16_fp32acc_seq_rne`, `selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most1`, `selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most4`, `selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most8`, `selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most16`, `selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most32`, `selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most64`, `selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most128`.

Ranking control: the k most sensitive units upgraded vs the k least sensitive.

| sweep | k | cost (most) | cost (least) | KL mean (most) | KL mean (least) | flips most / least |
| --- | --- | --- | --- | --- | --- | --- |
| `bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne` | 4 | 8.533 | 8.100 | 5.645e-02 | 1.864e-01 | 8 / 6 |
| `bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne` | 16 | 10.133 | 8.467 | 1.088e-02 | 1.671e-01 | 4 / 7 |
| `bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne` | 64 | 15.017 | 10.200 | 4.362e-03 | 1.591e-01 | 3 / 8 |

Most sensitive units for `bf16_bf16acc_seq_rne` (single-unit mean KL): `L29.down_proj` 7.398e-02, `L28.up_proj` 2.486e-02, `L11.gate_proj` 1.771e-02, `L11.up_proj` 7.693e-03, `L9.down_proj` 5.231e-03.

Most sensitive units for `bf16_bf16acc_chunk16_rne` (single-unit mean KL): `L9.down_proj` 3.350e-03, `L29.down_proj` 2.135e-03, `L28.up_proj` 1.169e-03, `L2.down_proj` 7.726e-04, `L28.down_proj` 6.605e-04.

## 5. Family `fp8-promotion`

Per-tensor-scaled FP8 E4M3 operands in every projection; Hopper-inspired 14-bit accumulation (paper-derived emulator, not hardware) with FP32 promotion every N_C products, versus FP64 accumulation (the FP8-operand accuracy floor). The selective sweep adds promotion every 128 products to the most sensitive projections.

Calibration prompts. **F** = on the (primary cost, mean KL) Pareto frontier. `accum` / `quant` are medians over units of local relative L2 error.

| plan | kind | acc add bits per mac | promotion fp32 adds per mac | upgraded MAC frac | accum (med) | quant (med) | logit rel L2 | KL mean | KL max | flips |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **F** `uniform.fp8t_hopper_ncinf` | uniform | 14.035 | 0.001 | 0.000 | 4.212e-04 | 3.197e-02 | 1.438e-01 | 8.313e-02 | 1.466e+00 | 9/80 |
| **F** `selective.fp8t_hopper_ncinf+fp8t_hopper_nc128.most4` | selective | 14.041 | 0.002 | 0.033 | 4.214e-04 | 3.191e-02 | 1.507e-01 | 7.775e-02 | 1.303e+00 | 9/80 |
| `selective.fp8t_hopper_ncinf+fp8t_hopper_nc128.most16` | selective | 14.057 | 0.002 | 0.128 | 4.193e-04 | 3.201e-02 | 1.358e-01 | 8.953e-02 | 1.730e+00 | 8/80 |
| `selective.fp8t_hopper_ncinf+fp8t_hopper_nc128.most64` | selective | 14.106 | 0.004 | 0.422 | 4.129e-04 | 3.219e-02 | 1.261e-01 | 8.993e-02 | 2.257e+00 | 8/80 |
| `uniform.fp8t_hopper_nc128` | uniform | 14.203 | 0.008 | 0.000 | 1.109e-04 | 3.179e-02 | 1.410e-01 | 9.041e-02 | 1.631e+00 | 9/80 |
| **F** `uniform.fp8t_hopper_nc32` | uniform | 14.750 | 0.031 | 0.000 | 7.253e-05 | 3.207e-02 | 1.271e-01 | 7.762e-02 | 1.321e+00 | 10/80 |
| **F** `uniform.fp8t_fp64acc` | uniform | 53.000 | 0.000 | 0.000 | 0.000e+00 | 3.194e-02 | 1.155e-01 | 7.660e-02 | 1.508e+00 | 7/80 |

Frontier on `promotion_fp32_adds_per_mac` instead: `uniform.fp8t_fp64acc`.

Most sensitive units for `fp8t_hopper_ncinf` (single-unit mean KL): `L11.down_proj` 3.359e-02, `L29.up_proj` 1.190e-02, `L28.down_proj` 1.028e-02, `L29.down_proj` 9.167e-03, `L2.down_proj` 7.380e-03.

## 6. Family `weight-format`

BF16 activations and FP64 accumulation in every projection; only the weight format changes (MXFP4, NVFP4, MXFP8 E4M3, BF16). The selective sweep keeps the most sensitive projections' weights in MXFP8 and the rest in MXFP4 (mixed-precision weight quantisation). Cost axis: weight storage bits per parameter, including scales.

Calibration prompts. **F** = on the (primary cost, mean KL) Pareto frontier. `accum` / `quant` are medians over units of local relative L2 error.

| plan | kind | weight bits per param | upgraded MAC frac | accum (med) | quant (med) | logit rel L2 | KL mean | KL max | flips |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **F** `uniform.a16_wmxfp4_fp64acc` | uniform | 4.250 | 0.000 | 0.000e+00 | 1.095e-01 | 6.619e-01 | 9.505e-01 | 1.004e+01 | 25/80 |
| **F** `selective.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.most1` | selective | 4.283 | 0.008 | 0.000e+00 | 1.092e-01 | 6.583e-01 | 9.380e-01 | 9.933e+00 | 24/80 |
| **F** `reverse.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.least4` | reverse_control | 4.292 | 0.010 | 0.000e+00 | 1.093e-01 | 6.643e-01 | 9.265e-01 | 1.003e+01 | 25/80 |
| **F** `selective.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.most2` | selective | 4.317 | 0.017 | 0.000e+00 | 1.085e-01 | 4.978e-01 | 7.481e-01 | 1.322e+01 | 28/80 |
| **F** `selective.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.most4` | selective | 4.383 | 0.033 | 0.000e+00 | 1.078e-01 | 4.212e-01 | 6.328e-01 | 6.283e+00 | 25/80 |
| `reverse.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.least16` | reverse_control | 4.408 | 0.040 | 0.000e+00 | 1.080e-01 | 6.716e-01 | 9.328e-01 | 9.997e+00 | 24/80 |
| **F** `uniform.a16_wnvfp4_fp64acc` | uniform | 4.500 | 0.000 | 0.000e+00 | 8.207e-02 | 4.789e-01 | 5.311e-01 | 1.109e+01 | 14/80 |
| **F** `selective.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.most8` | selective | 4.517 | 0.067 | 0.000e+00 | 1.071e-01 | 4.300e-01 | 4.857e-01 | 7.715e+00 | 23/80 |
| **F** `selective.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.most16` | selective | 4.763 | 0.128 | 0.000e+00 | 1.060e-01 | 2.985e-01 | 3.421e-01 | 3.979e+00 | 20/80 |
| `reverse.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.least64` | reverse_control | 5.046 | 0.199 | 0.000e+00 | 9.800e-02 | 6.427e-01 | 8.982e-01 | 1.000e+01 | 25/80 |
| `selective.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.most32` | selective | 5.088 | 0.209 | 0.000e+00 | 1.004e-01 | 2.445e-01 | 3.513e-01 | 6.450e+00 | 14/80 |
| **F** `selective.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.most64` | selective | 5.867 | 0.404 | 0.000e+00 | 9.487e-02 | 2.595e-01 | 2.771e-01 | 4.485e+00 | 11/80 |
| **F** `uniform.a16_wmxfp8_fp64acc` | uniform | 8.250 | 0.000 | 0.000e+00 | 2.767e-02 | 1.755e-01 | 1.863e-01 | 4.976e+00 | 10/80 |
| **F** `uniform.a16_wbf16_fp64acc` | uniform | 16.000 | 0.000 | 0.000e+00 | 1.452e-03 | 1.111e-02 | 4.002e-04 | 1.881e-02 | 0/80 |

Ranking control: the k most sensitive units upgraded vs the k least sensitive.

| sweep | k | cost (most) | cost (least) | KL mean (most) | KL mean (least) | flips most / least |
| --- | --- | --- | --- | --- | --- | --- |
| `a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc` | 4 | 4.383 | 4.292 | 6.328e-01 | 9.265e-01 | 25 / 25 |
| `a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc` | 16 | 4.763 | 4.408 | 3.421e-01 | 9.328e-01 | 20 / 24 |
| `a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc` | 64 | 5.867 | 5.046 | 2.771e-01 | 8.982e-01 | 11 / 25 |

Most sensitive units for `a16_wmxfp4_fp64acc` (single-unit mean KL): `L29.up_proj` 7.383e-01, `L2.down_proj` 5.997e-01, `L29.down_proj` 3.947e-01, `L9.down_proj` 2.966e-01, `L11.down_proj` 2.683e-01.

## 7. Budget selections and held-out validation

Cheapest *evaluated* plan meeting each budget on the calibration prompts (primary cost axis of the family), then re-run on the held-out prompts. Not a global optimum.

| family | budget | selected plan | cost | KL mean (cal) | flip rate (cal) | KL mean (held-out) | flip rate (held-out) | held-out meets budget |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bf16-accumulation | loose | `selective.bf16_bf16acc_chunk16_rne+bf16_fp32acc_seq_rne.most2` | 8.758 | 5.508e-03 | 0.0125 | 8.261e-03 | 0.0494 | yes |
| bf16-accumulation | moderate | `uniform.bf16_fp32acc_seq_rne` | 24.000 | 1.887e-04 | 0.0000 | 2.211e-04 | 0.0000 | yes |
| bf16-accumulation | strict | none satisfies | n/a | n/a | n/a | n/a | n/a | n/a |
| fp8-promotion | loose | none satisfies | n/a | n/a | n/a | n/a | n/a | n/a |
| fp8-promotion | moderate | none satisfies | n/a | n/a | n/a | n/a | n/a | n/a |
| fp8-promotion | strict | none satisfies | n/a | n/a | n/a | n/a | n/a | n/a |
| weight-format | loose | `uniform.a16_wbf16_fp64acc` | 16.000 | 4.002e-04 | 0.0000 | 2.248e-04 | 0.0123 | yes |
| weight-format | moderate | `uniform.a16_wbf16_fp64acc` | 16.000 | 4.002e-04 | 0.0000 | 2.248e-04 | 0.0123 | yes |
| weight-format | strict | none satisfies | n/a | n/a | n/a | n/a | n/a | n/a |

## 8. Measured wall-clock time (kept separate)

Measured on `cpu`. `emulator` is the NumPy emulation of every scope projection; `forward` is the hooked model forward pass, which contains the emulator time. No strategy here executes natively on this machine, so these numbers describe the research tool, not the cost of the strategy on hardware. They are not gated in CI.

| plan | prompt set | emulator (s) | forward (s) | plan total (s) |
| --- | --- | --- | --- | --- |
| `reference.uniform.fp32_fp64acc` | calibration | 0.36 | 0.86 | 1.20 |
| `bf16-accumulation.uniform.bf16_bf16acc_seq_rne` | calibration | 21.70 | 22.55 | 22.86 |
| `bf16-accumulation.uniform.bf16_bf16acc_chunk16_rne` | calibration | 22.26 | 23.02 | 23.31 |
| `bf16-accumulation.uniform.bf16_bf16acc_seq_kahan` | calibration | 48.03 | 48.80 | 49.11 |
| `bf16-accumulation.uniform.bf16_fp32acc_seq_rne` | calibration | 6.02 | 6.76 | 7.04 |
| `bf16-accumulation.uniform.bf16_fp64acc` | calibration | 0.55 | 1.27 | 1.55 |
| `bf16-accumulation.selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most1` | calibration | 21.46 | 22.22 | 22.51 |
| `bf16-accumulation.selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most2` | calibration | 21.34 | 22.07 | 22.36 |
| `bf16-accumulation.selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most4` | calibration | 21.15 | 21.88 | 22.17 |
| `bf16-accumulation.selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most8` | calibration | 20.62 | 21.36 | 21.64 |
| `bf16-accumulation.selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most16` | calibration | 19.62 | 20.36 | 20.65 |
| `bf16-accumulation.selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most32` | calibration | 17.91 | 18.64 | 18.93 |
| `bf16-accumulation.selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most64` | calibration | 14.87 | 15.60 | 15.90 |
| `bf16-accumulation.selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most128` | calibration | 10.05 | 10.80 | 11.11 |
| `bf16-accumulation.reverse.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.least4` | calibration | 21.46 | 22.20 | 22.49 |
| `bf16-accumulation.reverse.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.least16` | calibration | 21.01 | 21.77 | 22.06 |
| `bf16-accumulation.reverse.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.least64` | calibration | 18.91 | 19.65 | 19.95 |
| `bf16-accumulation.selective.bf16_bf16acc_chunk16_rne+bf16_fp32acc_seq_rne.most2` | calibration | 21.98 | 22.72 | 23.01 |
| `bf16-accumulation.selective.bf16_bf16acc_chunk16_rne+bf16_fp32acc_seq_rne.most8` | calibration | 21.16 | 21.90 | 22.19 |
| `bf16-accumulation.selective.bf16_bf16acc_chunk16_rne+bf16_fp32acc_seq_rne.most32` | calibration | 18.56 | 19.30 | 19.59 |
| `bf16-accumulation.uniform.bf16_bf16acc_seq_rne` | holdout | 21.74 | 22.48 | 22.76 |
| `bf16-accumulation.uniform.bf16_bf16acc_chunk16_rne` | holdout | 22.38 | 23.13 | 23.41 |
| `bf16-accumulation.uniform.bf16_fp32acc_seq_rne` | holdout | 6.09 | 6.82 | 7.10 |
| `bf16-accumulation.selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most1` | holdout | 21.57 | 22.31 | 22.59 |
| `bf16-accumulation.selective.bf16_bf16acc_chunk16_rne+bf16_fp32acc_seq_rne.most2` | holdout | 22.05 | 22.80 | 23.08 |
| `bf16-accumulation.selective.bf16_bf16acc_chunk16_rne+bf16_fp32acc_seq_rne.most8` | holdout | 21.24 | 21.99 | 22.27 |
| `bf16-accumulation.selective.bf16_bf16acc_chunk16_rne+bf16_fp32acc_seq_rne.most32` | holdout | 18.68 | 19.43 | 19.72 |
| `fp8-promotion.uniform.fp8t_hopper_ncinf` | calibration | 22.63 | 25.88 | 26.18 |
| `fp8-promotion.uniform.fp8t_hopper_nc128` | calibration | 22.76 | 26.03 | 26.44 |
| `fp8-promotion.uniform.fp8t_hopper_nc32` | calibration | 22.93 | 26.18 | 26.47 |
| `fp8-promotion.uniform.fp8t_fp64acc` | calibration | 3.04 | 6.26 | 6.55 |
| `fp8-promotion.selective.fp8t_hopper_ncinf+fp8t_hopper_nc128.most4` | calibration | 22.61 | 25.86 | 26.15 |
| `fp8-promotion.selective.fp8t_hopper_ncinf+fp8t_hopper_nc128.most16` | calibration | 22.63 | 25.87 | 26.16 |
| `fp8-promotion.selective.fp8t_hopper_ncinf+fp8t_hopper_nc128.most64` | calibration | 22.67 | 25.95 | 26.27 |
| `fp8-promotion.uniform.fp8t_hopper_ncinf` | holdout | 22.81 | 26.06 | 26.34 |
| `fp8-promotion.uniform.fp8t_hopper_nc32` | holdout | 23.10 | 26.33 | 26.61 |
| `fp8-promotion.uniform.fp8t_fp64acc` | holdout | 3.02 | 6.25 | 6.54 |
| `fp8-promotion.selective.fp8t_hopper_ncinf+fp8t_hopper_nc128.most4` | holdout | 22.85 | 26.10 | 26.38 |
| `weight-format.uniform.a16_wmxfp4_fp64acc` | calibration | 17.44 | 35.07 | 35.36 |
| `weight-format.uniform.a16_wnvfp4_fp64acc` | calibration | 16.59 | 33.41 | 33.70 |
| `weight-format.uniform.a16_wmxfp8_fp64acc` | calibration | 8.03 | 16.31 | 16.60 |
| `weight-format.uniform.a16_wbf16_fp64acc` | calibration | 0.56 | 1.28 | 1.57 |
| `weight-format.selective.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.most1` | calibration | 17.33 | 34.89 | 35.18 |
| `weight-format.selective.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.most2` | calibration | 17.24 | 34.76 | 35.05 |
| `weight-format.selective.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.most4` | calibration | 17.11 | 34.43 | 34.71 |
| `weight-format.selective.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.most8` | calibration | 16.81 | 33.90 | 34.20 |
| `weight-format.selective.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.most16` | calibration | 16.20 | 32.63 | 32.92 |
| `weight-format.selective.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.most32` | calibration | 15.51 | 31.24 | 31.54 |
| `weight-format.selective.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.most64` | calibration | 13.69 | 27.53 | 27.83 |
| `weight-format.reverse.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.least4` | calibration | 17.29 | 34.81 | 35.10 |
| `weight-format.reverse.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.least16` | calibration | 17.04 | 34.31 | 34.60 |
| `weight-format.reverse.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.least64` | calibration | 15.55 | 31.33 | 31.63 |
| `weight-format.uniform.a16_wmxfp4_fp64acc` | holdout | 17.40 | 35.07 | 35.35 |
| `weight-format.uniform.a16_wnvfp4_fp64acc` | holdout | 16.61 | 33.50 | 33.78 |
| `weight-format.uniform.a16_wmxfp8_fp64acc` | holdout | 8.04 | 16.33 | 16.61 |
| `weight-format.uniform.a16_wbf16_fp64acc` | holdout | 0.55 | 1.27 | 1.55 |
| `weight-format.selective.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.most1` | holdout | 17.30 | 34.85 | 35.13 |
| `weight-format.selective.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.most2` | holdout | 17.23 | 34.74 | 35.02 |
| `weight-format.selective.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.most4` | holdout | 17.11 | 34.47 | 34.75 |
| `weight-format.selective.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.most8` | holdout | 16.79 | 33.88 | 34.28 |
| `weight-format.selective.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.most16` | holdout | 16.19 | 32.65 | 32.94 |
| `weight-format.selective.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.most64` | holdout | 13.59 | 27.45 | 27.74 |
| `weight-format.reverse.a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc.least4` | holdout | 17.29 | 34.84 | 35.12 |
| `reference.uniform.fp32_fp64acc` | holdout | 0.26 | 0.67 | 0.95 |

## 9. Figures

![pareto_bf16-accumulation.png](figures/pareto_bf16-accumulation.png)
![selective_sweep_bf16-accumulation.png](figures/selective_sweep_bf16-accumulation.png)
![pareto_fp8-promotion.png](figures/pareto_fp8-promotion.png)
![selective_sweep_fp8-promotion.png](figures/selective_sweep_fp8-promotion.png)
![pareto_weight-format.png](figures/pareto_weight-format.png)
![selective_sweep_weight-format.png](figures/selective_sweep_weight-format.png)
![sensitivity_bf16-accumulation_bf16_bf16acc_seq_rne.png](figures/sensitivity_bf16-accumulation_bf16_bf16acc_seq_rne.png)
![sensitivity_bf16-accumulation_bf16_bf16acc_chunk16_rne.png](figures/sensitivity_bf16-accumulation_bf16_bf16acc_chunk16_rne.png)
![sensitivity_fp8-promotion_fp8t_hopper_ncinf.png](figures/sensitivity_fp8-promotion_fp8t_hopper_ncinf.png)
![sensitivity_weight-format_a16_wmxfp4_fp64acc.png](figures/sensitivity_weight-format_a16_wmxfp4_fp64acc.png)

## 10. What was measured, emulated and not tested

- Measured: model forward passes on `cpu` in `float32`; wall-clock times.
- Emulated: every scope projection's matmul under the plan's operand format and accumulator (software emulation of published rules; not hardware).
- Analytical: all `cost_*` quantities. No simulated cycles are reported: the idealised systolic cycle model does not depend on accumulator precision and the vectorised accumulator models have no cycle model.
- Not emulated: attention score and value products, softmax, norms, embeddings and the LM head run in the baseline backend.
- Teacher-forced next-token logits only. A small prompt set cannot show that a plan is safe in general; the held-out check tests only that the selection transfers to these other prompts.
- Sensitivity ranking is single-unit; interactions between units are captured only by evaluating the resulting plans end to end.

## 11. Reproduction

Re-run with the configuration in `manifest.json` (model revision, prompt ids, scope, families, budgets, seed).

```bash
python scripts/run_mitigation.py --revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2 --output-root results/mitigation
```
