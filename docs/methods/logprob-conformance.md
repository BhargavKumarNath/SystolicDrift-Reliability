# Method: log-prob conformance

When two execution paths score identical token sequences with identical weights, how far apart are their per-token log-probabilities? What importance ratio would an RL pipeline compute from that difference?

Results: [findings/logprob-conformance.md](../findings/logprob-conformance.md).

In PPO- and GRPO-style training, the rollout engine and the trainer compute `log p(token)` on different execution paths. Even with the same weights, numerical differences push `pi_trainer / pi_rollout` away from 1.

This experiment measures that numerical mismatch only. Both paths load the same checkpoint at the same time, so it says nothing about stale policies, asynchronous rollouts or off-policy drift.

## Execution paths

An `ExecutionPath` fixes four variables. A comparison changes one or two of them.

| Field | Values | Meaning |
| --- | --- | --- |
| `device` | `cpu`, `mps` | PyTorch backend |
| `dtype` | `float32`, `bfloat16`, `float16` | Parameter and activation dtype, cast from the same checkpoint |
| `prefill` | `full`, `N` | `full`: one forward, no KV cache (the trainer pattern). `N`: a `DynamicCache` fed in chunks of N with explicit positions. `N = 1` is token-by-token decode (the rollout pattern) |
| `emulate` | A configuration label | Emulation on every decoder projection via `LinearIntervention`. Full forward and `float32` only |

On the command line a path is `[LABEL:]key=value,...`, for example `bf16_decode:dtype=bfloat16,prefill=1`. Chunked prefill uses the guarded cache path from batch invariance, which checks that the cache holds every token.

## Sequences

Each path scores the tokenised prompts plus `--generate-tokens G` greedy tokens per prompt.

The continuation is generated on the reference path:
- with a full forward per step;
- breaking ties to the lowest token id;
- without stopping at EOS, so every prompt gains exactly G tokens.

The token ids are written to the manifest and scored by every path. Greedy tokens are high-probability tokens. They are not sampled rollouts.

## Metrics

For a sequence of T tokens, position `t = 0 .. T-2` predicts token `t + 1`:

- `logp_path(t) = log_softmax(z_path[t])[x_{t+1}]`, in float64 from the float32 host logits;
- `delta_t = logp_ref(t) - logp_cand(t)`;
- `ratio_t = exp(-delta_t)`: the importance ratio implied by using the candidate as the behaviour policy and the reference as the target.

| Group | Metrics |
| --- | --- |
| Token | `delta_mean` (signed, a systematic offset), `delta_mean_abs`, `delta_rms`, `delta_max_abs`, `ratio_min`, `ratio_max`, `frac_ratio_dev_gt_<eps>` for eps in {1e-3, 1e-2, 0.2}. 0.2 is the usual PPO clip range |
| Sequence | Per-sequence `sum_t delta_t` (log of the inverse sequence ratio), its max abs, the sequence ratio range, and the count of sequences with bitwise-equal logits |
| Distribution | KL, greedy flips, top-k overlap, reference top-1/top-2 margin, logit relative L2 over the scored positions |

`token_metrics.csv` also records, per token, the reference margin, the KL, and whether the scored token is the reference argmax. That shows whether mismatch concentrates on low-probability tokens.

The metric functions (`token_logprobs`, `logprob_conformance`, `sequence_logprob_deltas`) are NumPy-only and tested against closed forms in `tests/test_conformance.py`.

## Validity gates

1. **Run-to-run determinism.** Every path runs twice. A comparison is interpreted only if both of its paths reproduce bitwise. Otherwise it is written with `valid = false` and a reason, and `audit` exits 1.
2. **Identity control.** A candidate equal to the reference must give delta exactly 0, which the unit tests check.
3. **Hook hygiene.** Emulated projections run exactly once per forward, with one row per token. Hooks are removed on return and on exceptions.
4. **Same positions.** Both paths must produce `(T, V)` logits. A shape mismatch raises.

## Memory on 8 GB

- One model is resident at a time. Paths are grouped by `(device, dtype)`, and the reference model is reused for candidates that share it. A model is released (`gc.collect()`, plus `torch.mps.empty_cache()` on MPS) before the next one loads.
- Reference logits stay on the host, at `sum(T_i) * V` float32 values. For the default workload that is at most 75 MB. `--max-host-logit-elements` (default 64M, 256 MB) fails before a larger run.
- An emulated path copies every projection weight to the host while its hooks exist, about 425 MB for SmolLM2-135M.
- Measured peak RSS was 2.2 GB for the canonical run and 2.6 to 2.7 GB for CPU-only runs.

## Run

```bash
uv run systolic-drift audit --revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2 --generate-tokens 16 \
    --candidate decode:prefill=1 --candidate chunk8:prefill=8 \
    --candidate bf16:dtype=bfloat16 --candidate bf16_decode:dtype=bfloat16,prefill=1 \
    --candidate fp16:dtype=float16 \
    --candidate mps:device=mps --candidate mps_decode:device=mps,prefill=1 \
    --candidate mps_bf16:device=mps,dtype=bfloat16 \
    --candidate emu_bf16_fp32acc:emulate=bf16_fp32acc_seq_rne \
    --candidate emu_bf16_bf16acc_chunk16:emulate=bf16_bf16acc_chunk16_rne
```

This reproduces the canonical set of 10 candidates. CI runs the 7 CPU candidates.

## Limits

- No stale-policy, asynchronous or off-policy effects, by construction.
- Greedy continuations and prompt tokens only. Sampled low-probability tokens likely show more mismatch.
- Batch size 1 without padding. Batched rollouts add the differences that [batch-invariance](batch-invariance.md) measures.
- One model on one machine. Emulated paths are software, not hardware.
