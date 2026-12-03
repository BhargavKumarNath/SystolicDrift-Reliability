# Method: batch invariance

Does a fixed request (identical weights, identical token ids, teacher-forced) get bitwise-identical logits when only its execution context changes? If not, which operation first produces the difference?

Results: [findings/batch-invariance.md](../findings/batch-invariance.md).

## Terms

| Term | Meaning | Test |
| --- | --- | --- |
| Run-to-run determinism | Repeating one context with identical inputs gives bitwise-identical logits | Each context runs `--repeats` times (default 3). Every reference is re-run at the end |
| Batch invariance | A request's logits are unchanged when only batch size, slot or neighbours change | `batch_size`, `order`, `composition` |
| Execution-path invariance | A request's logits are unchanged under another declared execution change | `padding`, `prefill_chunk` |

Invariance is bitwise. KL, logit error and flips measure the size of a difference when there is one.

A difference between two contexts that are each run-to-run deterministic is a batch-dependent (or path-dependent) numerical difference. It is not random nondeterminism, and the reports never call it that.

## Dimensions

Each context changes one dimension relative to its baseline. Every request is also compared with itself run alone.

| Dimension | Varies | Held fixed | Baseline |
| --- | --- | --- | --- |
| `batch_size` | B in {2, 4, 8} | Equal-length requests (truncated to the shortest prompt), no padding, no mask | Request alone |
| `order` | Slot order reversed | Members, B = 4, equal length | Same batch, original order (matched) |
| `padding` | Explicit all-ones mask; left or right padding by 1 or 16 | B = 1 | Request alone |
| `composition` | The 3 neighbouring requests | B = 4, target in slot 0, padded length, padding side | First neighbour set (matched) |
| `prefill_chunk` | KV-cache prefill in chunks of 1, 4, 16; one cached call (`cache_full`) | B = 1, no padding | Request alone |

A matched baseline isolates one variable. For example, `composition` against its matched baseline changes only the neighbours' token content.

The execution contract (explicit positions, masks only when needed, the guarded KV cache) is in [architecture.md](../architecture.md#execution-contexts). Pad positions use the tokenizer pad id. SmolLM2 has none, so its EOS id (0) is used. Pad logits are discarded, and tests check that pad content cannot reach real tokens.

## Operation attribution

Every non-equal comparison is re-run under `tracing.LlamaOpTracer`. Each operation is then classified bitwise:

| Class | Inputs | Outputs | Meaning |
| --- | --- | --- | --- |
| `invariant` | equal | equal | Unaffected |
| `source` | equal | differ | Produced a context-dependent result from identical inputs |
| `propagated` | differ | differ | Carries an upstream difference |
| `absorbed` | differ | equal | Rounding absorbed the difference |

`attention_core` groups RoPE application, the cache update, masked SDPA and the head reshape. Traced logits must match untraced logits by SHA-256.

Two limits apply:
- Only the first affected layer's sources are identifiable. After that, everything is `propagated`.
- The class says which operation changed, not why (kernel selection or reduction split remain hypotheses).

## Kernel probe

`row_invariance_probe` applies one row-wise module to one request's real input rows, as `(1, M, K)` calls, and compares each row bitwise with the same rows computed at the request's own length T. Only the row count changes:
- for `M < T`, rows are processed in consecutive slices of at most M;
- for `M >= T`, rows are tiled cyclically.

Defaults:
- **Modules:** `L0.input_layernorm`, `L0.q_proj`, `L0.k_proj`, `L0.down_proj`, `lm_head`.
- **Row counts:** M in {1, 2, 3, 4, 8, 16, 32, 64, 128}.

The Core simulator is row-wise batch-invariant by construction (`tests/test_invariance.py::test_simulator_is_row_wise_batch_invariant`). It does not model the shape-dependent kernel selection that the probe observes on real backends.

## Run

```bash
uv run systolic-drift batch-audit --revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2              # CPU: 50 s, 1.4 GB
uv run systolic-drift batch-audit --revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2 --device mps # MPS: about 165 s, 1.9 GB
uv run systolic-drift batch-audit --threads 1 --repeats 5 --batch-sizes 2,4
```

Default workload: 8 `batch_v0_3` prompts, 114 contexts, 132 comparisons. `max_contexts`, `--max-batch-tokens` and `--max-attributions` are validated before the model runs.

To compare a new run with the canonical CPU result bitwise, use `logits_metrics.json["logits_sha256"]`.

## Limits

- Llama family in FP32, verified on SmolLM2-135M. bf16 and fp16 are not validated.
- Teacher-forced only. Chunked prefill is B = 1. Decode-time batching and generation are not tested.
- Results are properties of a backend (torch version, BLAS, attention implementation, OS, hardware, thread count), not of the model. The CI runner differs from the M1 (see the [runner reference](../../results/ci_reference/macos-15-arm64/batch_invariance/PROVENANCE.md)).
- No NVIDIA, vLLM or multi-GPU behaviour is measured or emulated.
