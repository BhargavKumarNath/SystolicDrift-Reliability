# SystolicDrift batch-invariance report: `20261203T214237Z_9d0beadc`

## 1. Validity checks

- Run-to-run determinism (3 back-to-back executions per context, tolerance 0): **PASS** (114/114 contexts bitwise deterministic).
- Reference revisit (each request re-executed alone at the end): **PASS**.
- Trace control (traced logits bitwise equal to untraced logits): **PASS** (64 attributed comparisons, 0 failures, 0 skipped over the limit).

## 2. Setup

- Model: `HuggingFaceTB/SmolLM2-135M` revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`, float32, attention `sdpa`.
- Backend: `mps`, torch 2.15.0, transformers 5.24.1, BLAS `accelerate`, 4 threads, deterministic algorithms True, macOS-27.2.1-arm64-arm-64bit.
- Workload: 8 prompts, teacher-forced. Natural-length requests (13, 27, 21, 19, 14, 24, 20, 23 tokens) and the same prompts truncated to 13 tokens for the equal-length batch-size and order dimensions. Pad token id 0 (masked).
- Reference: each request alone on mps in float32: batch size 1, no padding, no mask, one forward pass, no KV cache, same process. A reference for invariance, not a mathematically exact result.

Terminology. *Run-to-run determinism*: repeating one context gives bitwise-identical logits. *Batch invariance*: a request's logits are bitwise identical when only batch size, slot or neighbours change. *Execution-path invariance*: bitwise identical under the declared execution change (padding, mask, chunked prefill, cache path). A difference is a *batch-dependent* or *execution-path-dependent numerical difference*, not random nondeterminism, when the contexts involved are themselves run-to-run deterministic.

- `batch_size`: Batch size B (equal-length requests, no padding or mask). Baseline: alone.
- `order`: Slot order reversed (same members and B). Matched baseline: original order.
- `padding`: Batch size 1 with an explicit all-ones mask, or padded by e tokens on one side.
- `composition`: Different neighbours at fixed B, slot 0, padded length and side. Matched baseline: first neighbour set.
- `prefill_chunk`: Batch size 1, KV-cache prefill in chunks of c tokens or one cached call.

## 3. Invariance by dimension

| dimension | varied | vs | bitwise equal | positions differing | max abs logit diff | max mean KL | max KL | greedy flips |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| batch_size | batch_size=2 | vs_reference | 0/2 | 26/26 | 1.478e-04 | 5.634e-11 | 2.467e-10 | 0 |
| batch_size | batch_size=4 | vs_reference | 0/4 | 52/52 | 1.593e-04 | 5.634e-11 | 2.467e-10 | 0 |
| batch_size | batch_size=8 | vs_reference | 0/8 | 104/104 | 1.593e-04 | 5.634e-11 | 2.467e-10 | 0 |
| order | reversed_order_b4 | vs_matched | 4/4 | 0/52 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0 |
| order | reversed_order_b4 | vs_reference | 0/4 | 52/52 | 1.593e-04 | 5.634e-11 | 2.467e-10 | 0 |
| padding | explicit_all_ones_mask | vs_reference | 8/8 | 0/161 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0 |
| padding | left_pad+1 | vs_reference | 0/8 | 145/161 | 7.677e-05 | 2.262e-11 | 7.912e-11 | 0 |
| padding | left_pad+16 | vs_reference | 0/8 | 65/161 | 1.202e-04 | 3.314e-11 | 1.662e-10 | 0 |
| padding | right_pad+1 | vs_reference | 8/8 | 0/161 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0 |
| padding | right_pad+16 | vs_reference | 6/8 | 27/161 | 1.202e-04 | 3.314e-11 | 1.662e-10 | 0 |
| composition | neighbours_set1 | vs_matched | 8/8 | 0/161 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0 |
| composition | neighbours_set2 | vs_matched | 8/8 | 0/161 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0 |
| composition | neighbours_set0 | vs_reference | 6/8 | 27/161 | 1.202e-04 | 3.314e-11 | 1.662e-10 | 0 |
| composition | neighbours_set1 | vs_reference | 6/8 | 27/161 | 1.202e-04 | 3.314e-11 | 1.662e-10 | 0 |
| composition | neighbours_set2 | vs_reference | 6/8 | 27/161 | 1.202e-04 | 3.314e-11 | 1.662e-10 | 0 |
| prefill_chunk | cache_full | vs_reference | 8/8 | 0/161 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0 |
| prefill_chunk | chunk=1 | vs_reference | 0/8 | 161/161 | 3.691e-04 | 1.468e-10 | 1.908e-09 | 0 |
| prefill_chunk | chunk=16 | vs_reference | 0/6 | 38/134 | 8.392e-05 | 8.209e-12 | 5.494e-11 | 0 |
| prefill_chunk | chunk=4 | vs_reference | 0/8 | 161/161 | 3.777e-04 | 1.558e-10 | 1.827e-09 | 0 |

KL is `KL(P_baseline || P_candidate)` in nats from a float64 log-softmax. Logit differences are absolute (logit units).

## 4. Operation attribution

For every non-bitwise-equal comparison both executions were re-run with read-only hooks on every RMSNorm, projection, rotary embedding, final norm and `lm_head`. An operation is a *source* when its captured inputs are bitwise equal in both contexts but its output differs. Pseudo-operations (`attention_core` = RoPE + cache + masked SDPA, `mlp_act`, residual adds) are derived from neighbouring captures. The classification says which operation produced a context-dependent result on this backend; it does not establish why (kernel selection, reduction split or vectorisation are hypotheses).

| dimension | vs | first source operation kind |
| --- | --- | --- |
| batch_size | vs_reference | `k_proj` x14 |
| composition | vs_reference | `k_proj` x6 |
| order | vs_reference | `k_proj` x4 |
| padding | vs_reference | `attention_core` x14, `k_proj` x4 |
| prefill_chunk | vs_reference | `input_layernorm` x8, `q_proj` x14 |

First affected decoder layer: min 0, max 0 over 64 attributed comparisons.

### Kernel probe: row-wise modules versus row count

Each module is applied to the real input rows of one request (captured from its batch-size-1 reference) as a `(1, M, K)` input. For `M` below the request length the first `M` rows are used; above it the rows are repeated cyclically. Rows are compared bitwise with the same rows computed at the request's own length. Only the row count changes, so a difference means the kernel's per-row result depends on the number of rows it is given.

| module | type | request rows | row counts tested | row counts not bitwise equal | max abs diff |
| --- | --- | --- | --- | --- | --- |
| `L0.input_layernorm` | LlamaRMSNorm | 13 | 1, 2, 3, 4, 8, 16, 32, 64, 128 | 1 | 1.192e-07 |
| `L0.q_proj` | Linear | 13 | 1, 2, 3, 4, 8, 16, 32, 64, 128 | 1, 2, 3, 4, 8 | 7.629e-06 |
| `L0.k_proj` | Linear | 13 | 1, 2, 3, 4, 8, 16, 32, 64, 128 | 1, 2, 3, 4, 16, 32, 64, 128 | 1.335e-05 |
| `L0.down_proj` | Linear | 13 | 1, 2, 3, 4, 8, 16, 32, 64, 128 | 1, 2, 3, 4, 8 | 2.480e-05 |
| `lm_head` | Linear | 13 | 1, 2, 3, 4, 8, 16, 32, 64, 128 | 1, 2, 3, 4, 8 | 3.624e-05 |

## 5. Token-level effects

No greedy (argmax) flips in 132 comparisons. This is a valid negative result for this model, prompt set and backend only.

## 6. Measured wall-clock time (separate from numerics)

Median of the repeated executions, measured on this machine with `time.perf_counter` (MPS is synchronised). Not simulated. This experiment does not use the SystolicDrift simulator, so there are no simulated cycles. Timings are indicative only (small workloads, no warm-up isolation).

| dimension | varied | contexts | real tokens | pad tokens | sum of median wall [ms] | real tokens / s |
| --- | --- | --- | --- | --- | --- | --- |
| batch_size | batch_size=2 | 1 | 26 | 0 | 38.1 | 683 |
| batch_size | batch_size=4 | 1 | 52 | 0 | 46.4 | 1121 |
| batch_size | batch_size=8 | 1 | 104 | 0 | 59.7 | 1741 |
| composition | neighbours_set0 | 8 | 644 | 220 | 468.9 | 1373 |
| composition | neighbours_set1 | 8 | 644 | 220 | 473.9 | 1359 |
| composition | neighbours_set2 | 8 | 644 | 220 | 478.3 | 1346 |
| order | reversed_order_b4 | 1 | 52 | 0 | 46.8 | 1112 |
| padding | explicit_all_ones_mask | 8 | 161 | 0 | 298.2 | 540 |
| padding | left_pad+1 | 8 | 161 | 8 | 299.8 | 537 |
| padding | left_pad+16 | 8 | 161 | 128 | 330.0 | 488 |
| padding | right_pad+1 | 8 | 161 | 8 | 300.0 | 537 |
| padding | right_pad+16 | 8 | 161 | 128 | 340.3 | 473 |
| prefill_chunk | cache_full | 8 | 161 | 0 | 309.7 | 520 |
| prefill_chunk | chunk=1 | 8 | 161 | 0 | 3413.0 | 47 |
| prefill_chunk | chunk=16 | 6 | 134 | 0 | 418.5 | 320 |
| prefill_chunk | chunk=4 | 8 | 161 | 0 | 1268.2 | 127 |
| reference | batch_size=1 | 16 | 265 | 0 | 587.7 | 451 |

## Figures

![logit_deviation_by_context.png](figures/logit_deviation_by_context.png)
![residual_deviation_by_layer.png](figures/residual_deviation_by_layer.png)

## 7. Limitations

- Measured on one backend (`mps`, float32) in one process. Bitwise results can change with the torch version, BLAS library, thread count, attention implementation or hardware; they are not a property of the model.
- Teacher-forced only; no free-running generation. Chunked prefill is batch size 1; batched chunked prefill and decode-time batching are not tested.
- Llama-family models only (explicit module paths). Results describe this prompt set and these sequence lengths.
- Attribution localises the first context-dependent operation; it does not inspect kernels. Pseudo-operations group several tensor ops (e.g. RoPE + SDPA).
- No NVIDIA, vLLM or multi-GPU behaviour is measured or emulated here.

## 8. Reproduction

Re-run with the configuration in `manifest.json` (model revision, prompt ids, token ids, spec, seed, thread count). `logits_metrics.json` holds the SHA-256 of every request's logits in every context for bitwise comparison across runs.

```bash
python scripts/run_batch_invariance.py --revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2 --device mps --output-root systolic-drift-results/rerun/batch_mps
```
