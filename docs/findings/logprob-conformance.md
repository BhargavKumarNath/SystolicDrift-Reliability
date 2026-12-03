# Findings: log-prob conformance

Canonical result: `results/conformance/experiment_20261203T214834Z_dd7f7813/`. Method: [methods/logprob-conformance.md](../methods/logprob-conformance.md).

**Setup.**
- **Model:** SmolLM2-135M @ `93efa2f0`, on an Apple M1 (8 GB, macOS 27).
- **Workload:** the 8 packaged `batch_v0_3` prompts plus 16 greedy tokens each, generated on the reference path. 281 scored tokens in total.
- **Reference:** CPU, FP32, one full forward with no KV cache (the trainer pattern).
- **Candidates:** ten, each changing one or two variables.
- **Validity:** every path, the reference included, reproduced its logits bitwise on a second execution, so all ten comparisons are valid.
- **Cost:** 243 s, 2.2 GB peak RSS.

| Candidate (change from reference) | Mean abs delta | Max abs delta | Ratio range | Tokens abs(ratio - 1) > 1% | > 0.2 (PPO clip) | Greedy flips / 281 | Mean KL |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `chunk8`: KV-cache prefill in chunks of 8 | 3.2e-6 | 2.6e-5 | 0.99997 to 1.00002 | 0% | 0% | 0 | 1.9e-11 |
| `decode`: token-by-token decode | 5.5e-6 | 8.7e-5 | 0.99991 to 1.00008 | 0% | 0% | 0 | 8.0e-11 |
| `mps`: MPS backend | 3.7e-6 | 2.9e-5 | 0.99997 to 1.00002 | 0% | 0% | 0 | 2.3e-11 |
| `mps_decode`: MPS + decode | 5.5e-6 | 7.9e-5 | 0.99992 to 1.00006 | 0% | 0% | 0 | 6.9e-11 |
| `fp16`: FP16 model | 3.8e-3 | 0.069 | 0.938 to 1.071 | 6.4% | 0% | 1 | 4.8e-5 |
| `emu_bf16_fp32acc`: BF16 operands, FP32 accumulation, every projection (emulated) | 6.8e-3 | 0.100 | 0.921 to 1.106 | 19.6% | 0% | 0 | 1.3e-4 |
| `bf16`: BF16 model | 0.039 | 1.646 | 0.193 to 1.435 | 61.2% | 2.5% | 6 | 7.2e-3 |
| `bf16_decode`: BF16 + decode | 0.037 | 1.646 | 0.193 to 1.435 | 58.7% | 2.1% | 11 | 7.2e-3 |
| `mps_bf16`: MPS + BF16 | 0.036 | 1.646 | 0.193 to 1.271 | 56.6% | 2.1% | 7 | 7.4e-3 |
| `emu_bf16_bf16acc_chunk16`: BF16 operands, BF16 accumulation in chunks of 16 (emulated) | 0.061 | 1.433 | 0.238 to 1.796 | 67.6% | 5.3% | 10 | 1.0e-2 |

![Per-token log-probability mismatch by execution path](../../figures/v10_conformance_logprob_mismatch.png)

## Summary

1. **FP32 execution-path changes are negligible for importance ratios.**
   - KV-cache decode, chunked prefill and MPS move log-probabilities by at most 8.7e-5 nats.
   - No token's ratio is off by more than 1e-4, and nothing flips.
   - KL stays below 1e-10.

   It is still not bitwise: 0 of 8 sequences have equal logits.
2. **Model dtype dominates.** A BF16 model moves log-probabilities about 7,000x more than any FP32 path change:
   - mean abs delta of 0.036 to 0.039 nats;
   - 57% to 61% of tokens with a ratio more than 1% from 1;
   - 2.1% to 2.5% of tokens outside the PPO clip range (0.8 to 1.2) from numerics alone;
   - a worst-case ratio of 0.19.

   FP16 is about 10x smaller (mean abs 0.0038, no token outside the clip range), because it has 3 more significand bits.
3. **Path changes add little on top of BF16.** BF16 with decode, or on MPS, is within 7% of BF16 alone.
4. **BF16 projection operands explain about one sixth of the BF16 model's mismatch.**
   - Emulating BF16 operands with FP32 accumulation in all 210 projections gives 0.0068, against 0.039 for the BF16 model. The rest comes from what a BF16 model also rounds: the residual stream, norms, attention, the LM head and in-kernel accumulation.
   - With BF16 chunked accumulation as well, the projections alone exceed the BF16 model: 0.061, with 5.3% of tokens outside the clip range.
5. **Mismatch concentrates on low-probability tokens.**
   - On every path, `abs(delta)` rises with reference surprisal (Spearman 0.52 to 0.75).
   - Tokens with `abs(delta) > 0.2` have a median reference log-prob of -3.6 to -6.9, against -0.76 overall.
   - The largest delta, 1.65 nats on all three BF16 paths, is a prompt token with reference log-prob -10.5.
   - On BF16 paths, greedy tokens show 2.3x to 2.8x less mismatch than prompt tokens.

   Sampled rollouts contain more low-probability tokens than greedy continuations, so they likely see more mismatch. This run does not measure them.

## CI calibration

A second process and a `--threads 1` run reproduced every CPU row bitwise: 1,967 token rows, 56 sequence rows and 7 comparison rows.

Cross-platform tolerances in `scripts/ci/gates/logprob_conformance.sh` came from the canonical run's MPS paths:
- absolute bounds about 10x the FP32 path magnitudes;
- symmetric ratio bounds about 5x the BF16 CPU-vs-MPS deviation (6.1% mean abs delta, 2.6% KL, 19% max sequence delta, 1 flip).

The gate fails on a planted 1.5x KL change and on a planted FP32 greedy flip. It has passed on the GitHub runner in every regression run since it was added (runs 46269096075 and 46273445832).

## Limits

- One 135M model on one machine, CPU and MPS.
- Teacher-forced, 8 prompts plus greedy continuations, batch size 1. No sampled, batched or padded rollouts, no training, no stale policies.
- Emulated paths are software emulation of declared arithmetic on decoder projections.

## Reproduce

```bash
uv run systolic-drift reproduce results/conformance/experiment_20261203T214834Z_dd7f7813 --diff
```
