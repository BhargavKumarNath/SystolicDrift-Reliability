# Findings: batch invariance

Canonical results:
- **CPU:** `results/batch_invariance/experiment_20261203T214049Z_a8d2a918/` (72 s originally, 50 s with v1.0; peak RSS about 1.4 GB).
- **MPS:** `results/batch_invariance/experiment_20261203T214237Z_9d0beadc/` (165 s, peak footprint 1.9 GB). Measured locally only.

Method: [methods/batch-invariance.md](../methods/batch-invariance.md).

**Setup.**
- **Model:** SmolLM2-135M @ `93efa2f0`, FP32, SDPA, torch 2.15.0, transformers 5.24.1.
- **Machine:** Apple M1, 8 GB, macOS 27, deterministic algorithms on.
- **Backends:** CPU (Accelerate, 4 threads) and MPS, each a separate run.
- **Workload:** 8 prompts of 13 to 27 tokens, teacher-forced, 114 contexts and 132 comparisons per backend.

Nothing here emulates or measures NVIDIA hardware, CUDA or vLLM.

## Validity

| Check | CPU | MPS |
| --- | --- | --- |
| Run-to-run determinism (3 runs per context, tolerance 0) | 114/114 | 114/114 |
| Reference revisit | 16/16 | 16/16 |
| Trace controls | 61/61 | 64/64 |
| Non-finite logits | 0 | 0 |

On CPU, two further checks reproduced all 200 per-request logit digests, every comparison, attribution and probe exactly:
- a second process;
- `torch.set_num_threads(1)` instead of 4.

Every difference below is therefore deterministic and context-dependent.

## Summary

1. **CPU is batch-invariant on this workload, and MPS is not.** On CPU a request's logits are bitwise identical at B = 1, 2, 4 and 8, in any slot. On MPS every batched comparison differs (all 104 positions at B = 8), yet each MPS context is run-to-run deterministic. Same model, weights, tokens and machine: batch invariance is a property of the backend.
2. **Shapes matter, neighbours do not.** At a fixed shape, changing the other requests or their order never changed the target: 20 of 20 matched comparisons were equal on each backend.
3. **Neither backend is execution-path invariant.**
   - **Changes the logits on both backends:** padding (on CPU, even by one token) and chunked prefill.
   - **Changes nothing:** an explicit all-ones mask, or the full prompt through the KV-cache path in one call (16 of 16 equal on each).
4. **On CPU the difference starts in attention or in single-row GEMMs. On MPS it starts in `k_proj`.**
   - On CPU, padding and multi-token chunks first differ in `attention_core`, and single-token chunks in `q_proj`.
   - On MPS, batching first differs in `k_proj`.
   - The kernel probe confirms both.
5. **No prediction changed.**
   - Greedy flips: 0 in 264 comparisons.
   - Largest logit difference: 5.6e-4. Largest KL: 4.3e-9 nats.
   - The smallest top-1/top-2 margin in the workload (8.0e-3) is 14x the largest deviation.

   This is a negative result for this model, FP32 and teacher forcing only.

## Invariance by dimension

Each cell is bitwise-equal comparisons out of total, against the request alone unless the row says matched.

| Dimension | Varied | CPU equal | CPU max abs logit diff | MPS equal | MPS max abs logit diff |
| --- | --- | --- | --- | --- | --- |
| `batch_size` | B = 2, 4, 8 | **14/14** | 0 | **0/14** | 1.6e-4 |
| `order` | reversed, B = 4 (matched) | 4/4 | 0 | 4/4 | 0 |
| `order` | reversed, B = 4 (vs alone) | 4/4 | 0 | 0/4 | 1.6e-4 |
| `padding` | explicit all-ones mask | 8/8 | 0 | 8/8 | 0 |
| `padding` | right +1 | 5/8 | 8.5e-5 | 8/8 | 0 |
| `padding` | right +16 | 2/8 | 8.5e-5 | 6/8 | 1.2e-4 |
| `padding` | left +1 | 0/8 | 9.0e-5 | 0/8 | 7.7e-5 |
| `padding` | left +16 | 1/8 | 7.7e-5 | 0/8 | 1.2e-4 |
| `composition` | neighbours, fixed shape (matched) | 16/16 | 0 | 16/16 | 0 |
| `composition` | B = 4, padded to 27 (vs alone) | 9/24 | 6.7e-5 | 18/24 | 1.2e-4 |
| `prefill_chunk` | one cached call | 8/8 | 0 | 8/8 | 0 |
| `prefill_chunk` | chunk 16 | 0/6 | 7.5e-5 | 0/6 | 8.4e-5 |
| `prefill_chunk` | chunk 4 | 0/8 | 8.7e-5 | 0/8 | 3.8e-4 |
| `prefill_chunk` | chunk 1 | 0/8 | 5.6e-4 | 0/8 | 3.7e-4 |

![Bitwise invariance by dimension, CPU vs MPS](../../figures/v03_bitwise_invariance_by_dimension.png)

![Size of batch-dependent logit differences](../../figures/v03_logit_deviation_by_dimension.png)

## First source operation

Every non-equal comparison (61 on CPU, 64 on MPS) first differed in layer 0.

| Dimension | CPU | MPS |
| --- | --- | --- |
| `batch_size`, `order` vs alone | none (bitwise equal) | `k_proj` (18/18) |
| `padding` | `attention_core` (24/24) | `attention_core` (14), `k_proj` (4) |
| `composition` vs alone | `attention_core` (15/15) | `k_proj` (6/6) |
| `prefill_chunk` 1 | `q_proj` (8/8) | `input_layernorm` (8/8) |
| `prefill_chunk` 4 | `attention_core` (6), `q_proj` (2) | `q_proj` (8/8) |
| `prefill_chunk` 16 | `attention_core` (6/6) | `q_proj` (6/6) |

![First operation whose output changes with the batch context](../../figures/v03_first_source_operation.png)

## Kernel probe

The probe ran layer-0 modules and `lm_head` on one 13-token request's real rows, at different row counts.

| Module | CPU: row counts that change results | MPS: row counts that change results |
| --- | --- | --- |
| `L0.input_layernorm` | none | 1 (one row of 13) |
| `L0.q_proj` (576 to 576) | single-row calls only | every tested call of 1 to 8 rows |
| `L0.k_proj` (576 to 192) | single-row calls only | 1, and 16 to 128 rows |
| `L0.down_proj` (1536 to 576) | single-row calls only | every tested call of 1 to 8 rows |
| `lm_head` (576 to 49152) | single-row calls only | every tested call of 1 to 8 rows |

**CPU.** Every multi-row call from 2 to 128 rows is row-invariant. This matches the attribution: CPU projections are a source only when a chunk holds one token (chunk 1, and the one-token remainder of chunk 4 for the 13- and 21-token prompts).

**MPS.** `k_proj` changes at 16 rows and above, which covers the 26 to 104 rows of the batched contexts.

The probe shows that per-row GEMM results depend on row count. It does not identify the kernel or reduction split responsible.

## Measured throughput

These are medians of 3 repeats per context (`time.perf_counter`, MPS synchronised). They are indicative only, and kept separate from the numerics.

| Execution | CPU real tokens/s | MPS real tokens/s |
| --- | ---: | ---: |
| Request alone | 422 | 428 |
| B = 8, equal length | 1408 | 1699 |
| B = 4 with padding | 1120 | 1256 |
| Chunked prefill, 16 | 282 | 302 |
| Chunked prefill, 4 | 98 | 118 |
| Chunked prefill, 1 | 47 | 45 |

At B = 8, batching gives about 4x throughput on MPS and costs bitwise invariance. On CPU it gives about 3.3x and costs nothing numerically.

## On the CI runner

The GitHub runner (macos-15-arm64, macOS 15.8.2, 3 threads) differs from the M1:
- 32 of 132 `bitwise_equal` outcomes differ;
- batched requests (B = 2, 4, 8, composition) are not equal to the solo reference;
- several 16-token prefill chunks are equal.

Validity and magnitudes still pass, and two runner runs agree bitwise. The finding: bitwise CPU batch invariance differs between macOS 15 and macOS 27 builds of the same torch (2.15.0, Accelerate). Thread count also differed (3 vs 4). It did not matter on the M1, but was not re-tested on the runner. Details are in [the runner reference](../../results/ci_reference/macos-15-arm64/batch_invariance/PROVENANCE.md).

## Limits

- One backend configuration per run. Not a statement about other torch, BLAS, OS, thread or hardware configurations.
- Teacher-forced. Free-running decode can amplify a single flip.
- bf16 and fp16 models were not run.
- Attribution names the first changed operation in layer 0. Later sources are hidden behind `propagated`.

## Reproduce

```bash
uv run systolic-drift reproduce results/batch_invariance/experiment_20261203T214049Z_a8d2a918 --diff
uv run systolic-drift batch-audit --revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2 --device mps
```
