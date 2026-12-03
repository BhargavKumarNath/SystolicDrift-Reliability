# SystolicDrift mitigation report: `20261203T214850Z_893fdcfc`

Selective precision, reduction schedules and weight formats compared on accuracy against analytical arithmetic cost. Every emulated result is software emulation on `cpu`; nothing here is a hardware measurement.

## 1. Validity checks

- Baseline run-to-run determinism, calibration (tolerance 0): **PASS**.
- Baseline run-to-run determinism, held-out (tolerance 0): **PASS**.
- Plan control (all 28 scope projections hooked at once, original outputs replayed; bitwise vs baseline): **PASS**.
- Plan repeatability (first plan re-run with fresh hooks, tolerance 0): **PASS**.
- Hidden states before the first emulated layer bitwise unchanged in every plan and profile: **PASS**.

## 2. Setup

- Model: `systolic-drift-demo/random-llama` (revision `None`), 4 layers, dtype `float32`, attention `sdpa`.
- Backend: `cpu`, torch 2.15.0, transformers 5.24.1, numpy 2.5.5, Python 3.12.15, macOS-27.2.1-arm64-arm-64bit, 4 threads, deterministic algorithms True.
- Calibration: 4 prompts, 128 teacher-forced positions. Held-out: 4 prompts, 128 positions (no shared prompt id or text hash; dropped as overlapping: ['factual_capitals', 'code_fibonacci', 'science_boiling', 'narrative_village']). Batch size 1, no padding, no KV cache, max_seq_len 32.
- Scope: 28 of 28 decoder projections replaced in every plan (full decoder coverage). Not emulated: attention score/value products, norms, embeddings, LM head, and any decoder projection outside the scope run in the baseline backend.
- Behavioural reference: baseline: unmodified model forward pass on cpu in float32 (not mathematically exact).
- Error budgets (declared before the run): `loose` mean KL <= 0.01, flip rate <= 0.05; `moderate` mean KL <= 0.001, flip rate <= 0.025; `strict` mean KL <= 0.0001, flip rate <= 0.
- Emulation noise floor (`fp32_fp64acc` in every scope projection): mean KL 8.552e-13 calibration, 9.241e-13 held-out. Plans near this value are indistinguishable from the baseline backend.

## 3. Cost model (analytical, not cycles or time)

`acc add bits/MAC`: every accumulator addition weighted by the significand width it is performed in (BF16 8, FP32 24, FP64 53, Hopper-inspired inner adds 14, each FP32 promotion 24), divided by MACs. `state bits/output`: accumulator register bits per output in a streaming realisation (Kahan and chunked reduction hold two registers). `weight bits/param`: weight storage including block and tensor scales. These are first-order proxies (systolic_drift.cost); a frontier on them identifies configurations worth validating, not hardware-optimal ones.

## 4. Family `bf16-accumulation`

BF16 operands in every projection; only the accumulator changes: BF16 sequential (cheapest), BF16 in 16-element K chunks, BF16 with Kahan compensation, FP32, and FP64 (the BF16-operand accuracy floor). Selective sweeps upgrade the most sensitive projections to FP32 accumulation, from a sequential or a chunked BF16 base.

Calibration prompts. **F** = on the (primary cost, mean KL) Pareto frontier. `accum` / `quant` are medians over units of local relative L2 error.

| plan | kind | acc add bits per mac | acc state bits per output | upgraded MAC frac | accum (med) | quant (med) | logit rel L2 | KL mean | KL max | flips |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **F** `uniform.bf16_bf16acc_seq_rne` | uniform | 8.000 | 16.000 | 0.000 | 1.361e-02 | 2.348e-03 | 7.108e-02 | 3.333e-03 | 1.112e-02 | 17/128 |
| **F** `selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most1` | selective | 8.222 | 16.250 | 0.014 | 1.363e-02 | 2.353e-03 | 6.443e-02 | 2.769e-03 | 7.252e-03 | 13/128 |
| **F** `uniform.bf16_bf16acc_chunk16_rne` | uniform | 8.500 | 32.000 | 0.000 | 6.460e-03 | 2.344e-03 | 3.290e-02 | 7.061e-04 | 1.889e-03 | 7/128 |
| `selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most2` | selective | 8.667 | 16.750 | 0.042 | 1.353e-02 | 2.354e-03 | 5.789e-02 | 2.174e-03 | 5.467e-03 | 11/128 |
| **F** `selective.bf16_bf16acc_chunk16_rne+bf16_fp32acc_seq_rne.most2` | selective | 9.146 | 32.000 | 0.042 | 6.442e-03 | 2.341e-03 | 2.729e-02 | 4.870e-04 | 1.723e-03 | 4/128 |
| `reverse.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.least4` | reverse_control | 9.333 | 17.500 | 0.083 | 1.356e-02 | 2.342e-03 | 7.125e-02 | 3.345e-03 | 1.282e-02 | 16/128 |
| `selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most4` | selective | 9.778 | 17.500 | 0.111 | 1.353e-02 | 2.348e-03 | 4.726e-02 | 1.468e-03 | 3.354e-03 | 9/128 |
| `selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most8` | selective | 12.889 | 20.500 | 0.306 | 1.345e-02 | 2.345e-03 | 3.136e-02 | 6.476e-04 | 1.579e-03 | 4/128 |
| **F** `selective.bf16_bf16acc_chunk16_rne+bf16_fp32acc_seq_rne.most8` | selective | 13.236 | 32.000 | 0.306 | 6.339e-03 | 2.343e-03 | 1.769e-02 | 2.042e-04 | 5.800e-04 | 5/128 |
| `reverse.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.least16` | reverse_control | 16.000 | 24.500 | 0.500 | 7.687e-08 | 2.343e-03 | 6.849e-02 | 3.114e-03 | 1.288e-02 | 16/128 |
| `selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most16` | selective | 18.889 | 26.250 | 0.681 | 1.524e-07 | 2.344e-03 | 1.931e-02 | 2.409e-04 | 6.817e-04 | 3/128 |
| **F** `uniform.bf16_fp32acc_seq_rne` | uniform | 24.000 | 32.000 | 0.000 | 7.446e-08 | 2.353e-03 | 1.128e-02 | 8.333e-05 | 2.406e-04 | 2/128 |
| `uniform.bf16_bf16acc_seq_kahan` | uniform | 32.000 | 32.000 | 0.000 | 2.839e-03 | 2.338e-03 | 1.771e-02 | 2.090e-04 | 7.295e-04 | 2/128 |
| `uniform.bf16_fp64acc` | uniform | 53.000 | 64.000 | 0.000 | 0.000e+00 | 2.357e-03 | 1.131e-02 | 8.365e-05 | 2.401e-04 | 2/128 |

Frontier on `acc_state_bits_per_output` instead: `uniform.bf16_bf16acc_seq_rne`, `uniform.bf16_fp32acc_seq_rne`, `selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most1`, `selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most2`, `selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most4`, `selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most8`, `selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most16`.

Ranking control: the k most sensitive units upgraded vs the k least sensitive.

| sweep | k | cost (most) | cost (least) | KL mean (most) | KL mean (least) | flips most / least |
| --- | --- | --- | --- | --- | --- | --- |
| `bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne` | 4 | 9.778 | 9.333 | 1.468e-03 | 3.345e-03 | 9 / 16 |
| `bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne` | 16 | 18.889 | 16.000 | 2.409e-04 | 3.114e-03 | 3 / 16 |

Most sensitive units for `bf16_bf16acc_seq_rne` (single-unit mean KL): `L0.v_proj` 5.223e-04, `L0.o_proj` 5.061e-04, `L0.k_proj` 3.542e-04, `L0.down_proj` 3.134e-04, `L0.q_proj` 3.030e-04.

Most sensitive units for `bf16_bf16acc_chunk16_rne` (single-unit mean KL): `L0.o_proj` 1.319e-04, `L0.v_proj` 1.211e-04, `L0.k_proj` 8.734e-05, `L0.q_proj` 7.896e-05, `L0.gate_proj` 5.570e-05.

## 5. Budget selections and held-out validation

Cheapest *evaluated* plan meeting each budget on the calibration prompts (primary cost axis of the family), then re-run on the held-out prompts. Not a global optimum.

| family | budget | selected plan | cost | KL mean (cal) | flip rate (cal) | KL mean (held-out) | flip rate (held-out) | held-out meets budget |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bf16-accumulation | loose | `selective.bf16_bf16acc_chunk16_rne+bf16_fp32acc_seq_rne.most2` | 9.146 | 4.870e-04 | 0.0312 | 5.837e-04 | 0.0469 | yes |
| bf16-accumulation | moderate | `selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most16` | 18.889 | 2.409e-04 | 0.0234 | 2.696e-04 | 0.0156 | yes |
| bf16-accumulation | strict | none satisfies | n/a | n/a | n/a | n/a | n/a | n/a |

## 6. Measured wall-clock time (kept separate)

Measured on `cpu`. `emulator` is the NumPy emulation of every scope projection; `forward` is the hooked model forward pass, which contains the emulator time. No strategy here executes natively on this machine, so these numbers describe the research tool, not the cost of the strategy on hardware. They are not gated in CI.

| plan | prompt set | emulator (s) | forward (s) | plan total (s) |
| --- | --- | --- | --- | --- |
| `reference.uniform.fp32_fp64acc` | calibration | 0.00 | 0.01 | 0.02 |
| `bf16-accumulation.uniform.bf16_bf16acc_seq_rne` | calibration | 0.31 | 0.32 | 0.33 |
| `bf16-accumulation.uniform.bf16_bf16acc_chunk16_rne` | calibration | 0.32 | 0.33 | 0.34 |
| `bf16-accumulation.uniform.bf16_bf16acc_seq_kahan` | calibration | 0.68 | 0.69 | 0.70 |
| `bf16-accumulation.uniform.bf16_fp32acc_seq_rne` | calibration | 0.08 | 0.09 | 0.10 |
| `bf16-accumulation.uniform.bf16_fp64acc` | calibration | 0.01 | 0.02 | 0.03 |
| `bf16-accumulation.selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most1` | calibration | 0.30 | 0.32 | 0.32 |
| `bf16-accumulation.selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most2` | calibration | 0.30 | 0.31 | 0.32 |
| `bf16-accumulation.selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most4` | calibration | 0.28 | 0.29 | 0.30 |
| `bf16-accumulation.selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most8` | calibration | 0.25 | 0.27 | 0.28 |
| `bf16-accumulation.selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most16` | calibration | 0.18 | 0.20 | 0.21 |
| `bf16-accumulation.reverse.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.least4` | calibration | 0.29 | 0.31 | 0.31 |
| `bf16-accumulation.reverse.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.least16` | calibration | 0.19 | 0.20 | 0.21 |
| `bf16-accumulation.selective.bf16_bf16acc_chunk16_rne+bf16_fp32acc_seq_rne.most2` | calibration | 0.31 | 0.32 | 0.33 |
| `bf16-accumulation.selective.bf16_bf16acc_chunk16_rne+bf16_fp32acc_seq_rne.most8` | calibration | 0.24 | 0.26 | 0.27 |
| `bf16-accumulation.uniform.bf16_bf16acc_seq_rne` | holdout | 0.31 | 0.32 | 0.33 |
| `bf16-accumulation.uniform.bf16_bf16acc_chunk16_rne` | holdout | 0.32 | 0.33 | 0.34 |
| `bf16-accumulation.uniform.bf16_fp32acc_seq_rne` | holdout | 0.08 | 0.09 | 0.10 |
| `bf16-accumulation.selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most1` | holdout | 0.30 | 0.32 | 0.33 |
| `bf16-accumulation.selective.bf16_bf16acc_chunk16_rne+bf16_fp32acc_seq_rne.most2` | holdout | 0.30 | 0.32 | 0.33 |
| `bf16-accumulation.selective.bf16_bf16acc_chunk16_rne+bf16_fp32acc_seq_rne.most8` | holdout | 0.24 | 0.26 | 0.26 |
| `bf16-accumulation.selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most16` | holdout | 0.16 | 0.17 | 0.18 |
| `reference.uniform.fp32_fp64acc` | holdout | 0.00 | 0.01 | 0.02 |

## 7. Figures

![pareto_bf16-accumulation.png](figures/pareto_bf16-accumulation.png)
![selective_sweep_bf16-accumulation.png](figures/selective_sweep_bf16-accumulation.png)
![sensitivity_bf16-accumulation_bf16_bf16acc_seq_rne.png](figures/sensitivity_bf16-accumulation_bf16_bf16acc_seq_rne.png)
![sensitivity_bf16-accumulation_bf16_bf16acc_chunk16_rne.png](figures/sensitivity_bf16-accumulation_bf16_bf16acc_chunk16_rne.png)

## 8. What was measured, emulated and not tested

- Measured: model forward passes on `cpu` in `float32`; wall-clock times.
- Emulated: every scope projection's matmul under the plan's operand format and accumulator (software emulation of published rules; not hardware).
- Analytical: all `cost_*` quantities. No simulated cycles are reported: the idealised systolic cycle model does not depend on accumulator precision and the vectorised accumulator models have no cycle model.
- Not emulated: attention score and value products, softmax, norms, embeddings and the LM head run in the baseline backend.
- Teacher-forced next-token logits only. A small prompt set cannot show that a plan is safe in general; the held-out check tests only that the selection transfers to these other prompts.
- Sensitivity ranking is single-unit; interactions between units are captured only by evaluating the resulting plans end to end.

## 9. Reproduction

Re-run with the configuration in `manifest.json` (model revision, prompt ids, scope, families, budgets, seed).

```bash
systolic-drift demo --output-root systolic-drift-results/rerun/demo --html
```
