# SystolicDrift batch-invariance report: `20261203T214842Z_4eeb76c7`

## 1. Validity checks

- Run-to-run determinism (3 back-to-back executions per context, tolerance 0): **PASS** (116/116 contexts bitwise deterministic).
- Reference revisit (each request re-executed alone at the end): **PASS**.
- Trace control (traced logits bitwise equal to untraced logits): **PASS** (24 attributed comparisons, 0 failures, 0 skipped over the limit).

## 2. Setup

- Model: `systolic-drift-demo/random-llama` revision `None`, float32, attention `sdpa`.
- Backend: `cpu`, torch 2.15.0, transformers 5.24.1, BLAS `accelerate`, 4 threads, deterministic algorithms True, macOS-27.2.1-arm64-arm-64bit.
- Workload: 8 prompts, teacher-forced. Natural-length requests (32, 32, 32, 32, 32, 32, 32, 32 tokens) and the same prompts truncated to 32 tokens for the equal-length batch-size and order dimensions. Pad token id 1 (masked).
- Reference: each request alone on cpu in float32: batch size 1, no padding, no mask, one forward pass, no KV cache, same process. A reference for invariance, not a mathematically exact result.

Terminology. *Run-to-run determinism*: repeating one context gives bitwise-identical logits. *Batch invariance*: a request's logits are bitwise identical when only batch size, slot or neighbours change. *Execution-path invariance*: bitwise identical under the declared execution change (padding, mask, chunked prefill, cache path). A difference is a *batch-dependent* or *execution-path-dependent numerical difference*, not random nondeterminism, when the contexts involved are themselves run-to-run deterministic.

- `batch_size`: Batch size B (equal-length requests, no padding or mask). Baseline: alone.
- `order`: Slot order reversed (same members and B). Matched baseline: original order.
- `padding`: Batch size 1 with an explicit all-ones mask, or padded by e tokens on one side.
- `composition`: Different neighbours at fixed B, slot 0, padded length and side. Matched baseline: first neighbour set.
- `prefill_chunk`: Batch size 1, KV-cache prefill in chunks of c tokens or one cached call.

## 3. Invariance by dimension

| dimension | varied | vs | bitwise equal | positions differing | max abs logit diff | max mean KL | max KL | greedy flips |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| batch_size | batch_size=2 | vs_reference | 2/2 | 0/64 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0 |
| batch_size | batch_size=4 | vs_reference | 4/4 | 0/128 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0 |
| batch_size | batch_size=8 | vs_reference | 8/8 | 0/256 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0 |
| order | reversed_order_b4 | vs_matched | 4/4 | 0/128 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0 |
| order | reversed_order_b4 | vs_reference | 4/4 | 0/128 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0 |
| padding | explicit_all_ones_mask | vs_reference | 8/8 | 0/256 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0 |
| padding | left_pad+1 | vs_reference | 0/8 | 232/256 | 5.484e-06 | 5.374e-13 | 1.197e-12 | 0 |
| padding | left_pad+16 | vs_reference | 8/8 | 0/256 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0 |
| padding | right_pad+1 | vs_reference | 8/8 | 0/256 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0 |
| padding | right_pad+16 | vs_reference | 8/8 | 0/256 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0 |
| composition | neighbours_set1 | vs_matched | 8/8 | 0/256 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0 |
| composition | neighbours_set2 | vs_matched | 8/8 | 0/256 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0 |
| composition | neighbours_set0 | vs_reference | 8/8 | 0/256 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0 |
| composition | neighbours_set1 | vs_reference | 8/8 | 0/256 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0 |
| composition | neighbours_set2 | vs_reference | 8/8 | 0/256 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0 |
| prefill_chunk | cache_full | vs_reference | 8/8 | 0/256 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0 |
| prefill_chunk | chunk=1 | vs_reference | 0/8 | 256/256 | 1.052e-05 | 1.233e-12 | 4.760e-12 | 0 |
| prefill_chunk | chunk=16 | vs_reference | 8/8 | 0/256 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0 |
| prefill_chunk | chunk=4 | vs_reference | 0/8 | 248/256 | 5.662e-06 | 7.499e-13 | 1.829e-12 | 0 |

KL is `KL(P_baseline || P_candidate)` in nats from a float64 log-softmax. Logit differences are absolute (logit units).

## 4. Operation attribution

For every non-bitwise-equal comparison both executions were re-run with read-only hooks on every RMSNorm, projection, rotary embedding, final norm and `lm_head`. An operation is a *source* when its captured inputs are bitwise equal in both contexts but its output differs. Pseudo-operations (`attention_core` = RoPE + cache + masked SDPA, `mlp_act`, residual adds) are derived from neighbouring captures. The classification says which operation produced a context-dependent result on this backend; it does not establish why (kernel selection, reduction split or vectorisation are hypotheses).

| dimension | vs | first source operation kind |
| --- | --- | --- |
| padding | vs_reference | `attention_core` x8 |
| prefill_chunk | vs_reference | `attention_core` x8, `q_proj` x8 |

First affected decoder layer: min 0, max 0 over 24 attributed comparisons.

### Kernel probe: row-wise modules versus row count

Each module is applied to the real input rows of one request (captured from its batch-size-1 reference) as a `(1, M, K)` input. For `M` below the request length the first `M` rows are used; above it the rows are repeated cyclically. Rows are compared bitwise with the same rows computed at the request's own length. Only the row count changes, so a difference means the kernel's per-row result depends on the number of rows it is given.

| module | type | request rows | row counts tested | row counts not bitwise equal | max abs diff |
| --- | --- | --- | --- | --- | --- |
| `L0.input_layernorm` | LlamaRMSNorm | 32 | 1, 2, 3, 4, 8, 16, 32, 64, 128 | none | 0.000e+00 |
| `L0.q_proj` | Linear | 32 | 1, 2, 3, 4, 8, 16, 32, 64, 128 | 1 | 1.431e-06 |
| `L0.k_proj` | Linear | 32 | 1, 2, 3, 4, 8, 16, 32, 64, 128 | 1, 2, 3 | 1.907e-06 |
| `L0.down_proj` | Linear | 32 | 1, 2, 3, 4, 8, 16, 32, 64, 128 | 1 | 2.384e-06 |
| `lm_head` | Linear | 32 | 1, 2, 3, 4, 8, 16, 32, 64, 128 | 1 | 2.027e-06 |

## 5. Token-level effects

No greedy (argmax) flips in 134 comparisons. This is a valid negative result for this model, prompt set and backend only.

## 6. Measured wall-clock time (separate from numerics)

Median of the repeated executions, measured on this machine with `time.perf_counter` (MPS is synchronised). Not simulated. This experiment does not use the SystolicDrift simulator, so there are no simulated cycles. Timings are indicative only (small workloads, no warm-up isolation).

| dimension | varied | contexts | real tokens | pad tokens | sum of median wall [ms] | real tokens / s |
| --- | --- | --- | --- | --- | --- | --- |
| batch_size | batch_size=2 | 1 | 64 | 0 | 1.0 | 66067 |
| batch_size | batch_size=4 | 1 | 128 | 0 | 1.4 | 93699 |
| batch_size | batch_size=8 | 1 | 256 | 0 | 2.2 | 117977 |
| composition | neighbours_set0 | 8 | 1024 | 0 | 10.8 | 94973 |
| composition | neighbours_set1 | 8 | 1024 | 0 | 11.3 | 90237 |
| composition | neighbours_set2 | 8 | 1024 | 0 | 10.8 | 94647 |
| order | reversed_order_b4 | 1 | 128 | 0 | 1.3 | 95898 |
| padding | explicit_all_ones_mask | 8 | 256 | 0 | 6.6 | 38706 |
| padding | left_pad+1 | 8 | 256 | 8 | 7.4 | 34609 |
| padding | left_pad+16 | 8 | 256 | 128 | 7.7 | 33152 |
| padding | right_pad+1 | 8 | 256 | 8 | 7.4 | 34473 |
| padding | right_pad+16 | 8 | 256 | 128 | 7.8 | 32703 |
| prefill_chunk | cache_full | 8 | 256 | 0 | 7.1 | 36069 |
| prefill_chunk | chunk=1 | 8 | 256 | 0 | 144.8 | 1768 |
| prefill_chunk | chunk=16 | 8 | 256 | 0 | 12.8 | 20040 |
| prefill_chunk | chunk=4 | 8 | 256 | 0 | 46.3 | 5526 |
| reference | batch_size=1 | 16 | 512 | 0 | 13.2 | 38896 |

## Figures

![logit_deviation_by_context.png](figures/logit_deviation_by_context.png)
![residual_deviation_by_layer.png](figures/residual_deviation_by_layer.png)

## 7. Limitations

- Measured on one backend (`cpu`, float32) in one process. Bitwise results can change with the torch version, BLAS library, thread count, attention implementation or hardware; they are not a property of the model.
- Teacher-forced only; no free-running generation. Chunked prefill is batch size 1; batched chunked prefill and decode-time batching are not tested.
- Llama-family models only (explicit module paths). Results describe this prompt set and these sequence lengths.
- Attribution localises the first context-dependent operation; it does not inspect kernels. Pseudo-operations group several tensor ops (e.g. RoPE + SDPA).
- No NVIDIA, vLLM or multi-GPU behaviour is measured or emulated here.

## 8. Reproduction

Re-run with the configuration in `manifest.json` (model revision, prompt ids, token ids, spec, seed, thread count). `logits_metrics.json` holds the SHA-256 of every request's logits in every context for bitwise comparison across runs.

```bash
systolic-drift demo --output-root systolic-drift-results/rerun/demo --html
```
