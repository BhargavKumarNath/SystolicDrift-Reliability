# Method: arithmetic formats and accumulators

This experiment separates the two error sources of a low-precision matmul:
- **operand quantisation**, which comes from the format;
- **accumulation**, which comes from how the products are summed.

It measures them on seeded matrices and on SmolLM2-135M with one projection replaced at a time.

Results: [findings/arithmetic-formats.md](../findings/arithmetic-formats.md).

Everything here is software emulation of published rules. Nothing was validated against Hopper or Blackwell hardware, cuBLAS, Transformer Engine or vendor reference vectors.

## Operand formats

| Format | Element | Block along K | Scale | Source |
| --- | --- | --- | --- | --- |
| `mxfp4` | E2M1 | 32 | E8M0 (power of two) | OCP MX v1.0, Table 1, 5.3.3, 5.4.1, 6.3 |
| `mxfp8_e4m3`, `mxfp8_e5m2` | FP8 (OCP) | 32 | E8M0 | OCP MX v1.0, Table 1, 5.3.1 |
| `nvfp4` | E2M1 | 16 (16x16 for weights with `weight_block_2d`) | E4M3 per block plus FP32 per tensor | NVIDIA Transformer Engine 2.21 NVFP4 page |
| `fp8_e4m3_tensor` | FP8 E4M3 | none | FP32 per tensor, `amax / 448` | Standard per-tensor FP8 |
| `bf16`, `fp16`, `fp8_e4m3`, `fp8_e5m2`, `fp32` | element-wise | none | none | `dtypes.quantize_tensor` (FP8 unscaled, saturating) |

### OCP MX

The MX formats follow the specification:
- **Scale (6.3):** `X` = the largest power of two `<= max|V_i|`, divided by the largest power of two in the element type (2^2 for E2M1, 2^8 for E4M3, 2^15 for E5M2).
- **Elements:** `V_i / X` rounded to nearest even. Values above the element maximum (6, 448, 57344) are clamped with their sign kept. Values below half the smallest subnormal become 0.
- **E2M1:** values {0, 0.5, 1, 1.5, 2, 3, 4, 6}, no Inf or NaN.
- **E8M0:** bias 127, code 0xFF is NaN, no zero.

The 6.3 rule maps the block maximum into `[2^emax, 2^(emax+1))`, which exceeds the element maximum on part of that range (E2M1 `(6, 8)`, E4M3 `(448, 512)`). Some block maxima are therefore clamped, and the study records this as `operand_a_saturated_fraction`.

Section 4 of the spec leaves the scale algorithm out of scope, so these cases are choices:

| Case | Choice |
| --- | --- |
| All-zero block | `X = 2^-127`, elements 0 |
| Shared exponent outside -127..127 | Clamped (only reachable from float32 subnormals) |
| NaN or Inf in a block | `X = NaN`, whole block NaN (5.1) |
| K not a multiple of 32 | Last block zero-padded (6.2) |

### NVFP4

Per the TE page: `x = x_e2m1 * s_block * s_global`, with `s_global = global_amax / (448 * 6)` and `s_block = (block_amax / 6) / s_global` stored in E4M3. TE uses 16x16 weight blocks and 1x16 activation blocks.

Choices where the page is silent:

| Case | Choice |
| --- | --- |
| E4M3 rounding of `s_block` | Round to nearest even, saturating |
| Element quantisation | `x / (s_block * s_global)` in float32, then E2M1 RNE, saturating |
| `global_amax == 0` | `s_global = 1`, elements 0 |
| Block scale underflows | Block encodes zeros |
| Non-finite input | `ValueError` |

Stochastic rounding and the random Hadamard transform are gradient-only in TE and are not modelled. `s_global` is applied once, to the output.

`quantize_operand(..., block_size=n)` changes the block size while keeping the encodings. Any size other than 32 (MX) or 16 (NVFP4) is a research variant. `is_standard_block_size()` flags it, and study rows carry `standard_format = False`.

## Accumulators

### Hopper-inspired FP8 accumulation

This accumulator is derived from DeepSeek-V3 (arXiv:2412.19437), sections 3.3.2 and 3.5.2. The paper describes:
- 32 mantissa products aligned to the maximum exponent and truncated to 14 bits;
- 14-bit accumulation;
- promotion to FP32 registers every `N_C = 128` elements;
- "a maximum relative error of nearly 2%" at K = 4096 without promotion.

`HopperAccumulatorConfig` implements it per output element (defaults in brackets):
1. Products are exact.
2. Groups of `group_size` [32] are aligned to the group's largest product. Each product is truncated to `product_bits` [14] from its leading bit.
3. The group sum is added to an accumulator that keeps `accumulator_bits` [14] significant bits.
4. Every `promotion_interval` [128] products (`None` = never), the accumulator is added to an FP32 register (RNE) and reset.

The paper leaves some details unstated, so these are parameters:

| Detail | Default | Alternative tested |
| --- | --- | --- |
| Truncation direction | `toward_zero` | `floor` |
| Accumulator joins the alignment | no | yes |
| Alignment exponent | Leading bit of the product value | Exponent-field sum (not implemented) |
| `N_C < 32` | Groups shortened to `N_C` | n/a |

Not modelled:
- inner accumulator range and overflow;
- Tensor Core subnormal handling;
- scale multiplication at promotion.

These choices matter: at K = 4096 without promotion, the error ranges from 0.32% to 4.9% across the four combinations.

### Sequential, stochastic, Kahan, chunked

`SequentialAccumulatorConfig(acc_dtype, rounding, compensation, chunk_size, seed)` sums in K order and rounds after every multiply and add.

| Policy | Change | Stated cost |
| --- | --- | --- |
| `rne` | Reference | 1 add per MAC |
| `rounding="stochastic"` (BF16 only) | Adds 16 uniform random bits below the BF16 LSB, then truncates | 16 random bits per rounding, 2 roundings per MAC. Deterministic per seed |
| `compensation="kahan"` | Kahan compensation in `acc_dtype` | 4 adds per MAC, one extra register |
| `chunk_size=c` | Fixed chunks of c, then a K-order sum of chunk partials | Partial-sum storage, no extra precision |

With `rne` and no compensation, the result is bitwise equal to the output-stationary systolic schedules (`tests/test_accumulators.py`). `FP64AccumulatorConfig` uses FP64 BLAS to isolate the format.

## Separating the error sources

| Quantity | Candidate | Reference |
| --- | --- | --- |
| `input_quantization_error`, `quant_rel_l2` | FP64 product of the quantised operands, with scales | FP64 product of the originals |
| `accumulation_error`, `accum_rel_l2` | Emulator output | FP64 product of the same quantised operands |
| `injected_perturbation` | What the model received | Original backend output |

Scales depend on each call's own activation. The quantised reference is therefore computed inside the hook per call (`ProjectionCallRecord.quantized_reference`), never from concatenated activations.

## Configuration sets

`impact --config-set <name>`:

| Set | Varies | Held fixed |
| --- | --- | --- |
| `v0.4-accumulation` | FP64 vs Hopper-inspired at `N_C` in {16, 32, 64, 128, 256, inf} | Per-tensor FP8 E4M3 operands |
| `v0.4-formats` | BF16, FP8 unscaled, FP8 per-tensor, MXFP8, MXFP4, NVFP4, NVFP4 2D weights | FP64 accumulation |
| `v0.4-mitigation` | BF16 sequential RNE, stochastic, Kahan, 16-chunk; FP32 | BF16 operands |
| `v0.4` | Union, 18 configurations | |
| `v0.5-weight-formats` | Weight-only MXFP4, NVFP4, MXFP8, BF16 | BF16 activations, FP64 accumulation |

## Matmul study

`systolic-drift study` (NumPy only, seed 0, 138 rows, about 1.5 s):

| Part | Setup |
| --- | --- |
| S1, S1b: Hopper-inspired accumulation | Per-tensor FP8 operands. K in {256, 1024, 4096}. `N_C` in {16 ... 256, none}. Four truncation and alignment variants at K = 4096 |
| S2: block scaling and outliers | K = 1024, FP64 accumulation. Outlier channels 5, 300, 301, 777 scaled by 1x, 10x, 100x. Block sizes 16, 32, 64 |
| S3: reduction structure | K = 1024, BF16 accumulation of identical quantised operands. Chunks 8 to 128, full K, Kahan, stochastic rounding (3 seeds), FP32 |

Activations are standard normal `(16, K)`. Weights are normal `(K, 64)` with std 0.05.

## Run

```bash
uv run systolic-drift study                                               # matmul study, offline
uv run systolic-drift impact --revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2 \
    --config-set v0.4 --projections q_proj,down_proj --max-interventions 108   # 75 s, 1.2 to 1.5 GB
uv run systolic-drift impact --config-set v0.4-accumulation --layers 29 --projections down_proj
```

## Validation

| Check | Test |
| --- | --- |
| E2M1 codes, every tie, saturation, NaN | `tests/test_formats.py::TestE2M1` |
| E8M0 codes and range | `TestE8M0` |
| MX scale rule, clamping, zero and NaN blocks, padding, axis | `TestMXFP4`, `TestMXFP8` (hand-derived vectors) |
| NVFP4 global and block scales, 2D blocks | `TestNVFP4` |
| Hopper truncation, accumulator precision, promotion, alignment | `tests/test_accumulators.py::TestHopperInspired` |
| Wide-bit Hopper model equals the exact sum rounded once | `test_wide_bits_equal_exact_sum_rounded_once` |
| Sequential RNE equals systolic OS bitwise | `TestSequential` |
| Hook output equals direct emulation plus bias; per-call scales | `tests/test_arithmetic_impact.py` |

These tests show that the code implements the stated rules. They cannot show that the rules match hardware.

## Limits

- Not implemented: MXFP6, MXINT8, NVFP4 stochastic rounding and RHT, fine-grained FP8 scaling, FP8 attention, Neumaier summation.
- Stochastic rounding is BF16 only.
- At model level, one projection is replaced per run. Whole-model replacement is [selective-precision](selective-precision.md).
- The study uses Gaussian data. Real outlier structure enters only at model level.
- Costs are operation counts, not cycles, energy or measured runtime.
