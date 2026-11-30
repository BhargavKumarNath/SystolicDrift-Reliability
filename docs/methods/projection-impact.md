# Method: projection precision impact

This experiment replaces the output of one linear projection in a real model with an emulated result, and lets the rest of the model run unchanged. It asks how far the difference reaches into the final logits and greedy predictions.

Results: [findings/projection-impact.md](../findings/projection-impact.md). The same experiment with block-scaled formats is in [arithmetic-formats.md](arithmetic-formats.md).

## Executions

For every prompt and target projection:

1. **Baseline.** The unmodified model, run twice. The two runs must agree bitwise.
2. **Control.** The hook captures the projection output and replays it through the same host round-trip, cast and restore path that interventions use. Logits and every hidden state must equal the baseline within `--control-atol` (default 0, bitwise), and the replayed tensor must equal the original bitwise.
3. **Intervention.** The projection output is replaced by the emulated result (contract in [architecture.md](../architecture.md#projection-replacement-contract)).

If the baseline is not deterministic, or a target's control fails, that target's interventions are written as `skipped` with a reason. The first successful intervention is re-run on one prompt and must reproduce bitwise.

Hidden states before the intervened layer must be bitwise unchanged. With transformers 5.x Llama:
- `hidden_states[0]` is the embedding output;
- `hidden_states[i]` is the output of layer `i - 1`;
- `hidden_states[L]` is the final norm output.

## Default configurations

All use a 16x16 array and `M-N-K` loop order. Each pair differs in one variable.

| Label | Operands | Accumulator | Dataflow | Isolates (compared with) |
| --- | --- | --- | --- | --- |
| `fp32in_fp64acc_ws` | fp32 | fp64 | WS, K chunks of 16 | Injection noise floor (baseline) |
| `bf16in_fp32acc_ws` | bf16 | fp32 | WS | Operand quantisation (noise floor) |
| `bf16in_bf16acc_ws` | bf16 | bf16 | WS | Accumulator precision (`bf16in_fp32acc_ws`) |
| `bf16in_bf16acc_os_seq` | bf16 | bf16 | OS, sequential full K | Reduction order (`bf16in_bf16acc_ws`) |
| `fp8e4m3in_fp32acc_ws` | fp8 E4M3, unscaled, saturating | fp32 | WS | Operand format (`bf16in_fp32acc_ws`) |

`fp8e4m3in_fp32acc_ws` has no scaling. It probes the format, not a production FP8 recipe.

## Metrics

**Projection level.** Each is computed in float64 over all rows, and reports relative L2, max abs and cosine:

| Metric | Compares | Isolates |
| --- | --- | --- |
| `injected_perturbation` | Replacement vs original output | What the rest of the model receives |
| `accumulation_error` | Emulated vs FP64 product of the quantised operands | Accumulator and reduction order |
| `input_quantization_error` | FP64 product of the quantised operands vs of the originals | Operand quantisation |
| `simulated_vs_exact` | Emulated vs FP64 product of the originals | Both |
| `backend_vs_exact` | Original output vs FP64 product plus bias | The backend's own rounding: the floor for meaningful deviations |

**Logit level.** Computed per teacher-forced position:

- **Logit relative L2:** `||z_test - z_ref|| / ||z_ref||`, overall and per position.
- **KL:** `KL(P_ref || P_test)` in nats, from a float64 log-softmax. Positions where `P_ref` underflows contribute 0. Results are clamped at 0, because float64 cancellation gives about `-1e-17` for identical inputs.
- **Greedy flip rate:** fraction of positions where the argmax changes. Ties go to the lowest token id.
- **Top-k overlap** (default k = 5): stable sort, lower id first on ties.
- **Margins:** the reference top-1/top-2 margin, per position and at flipped positions.
- **First greedy divergence position:** per prompt.

**Propagation.**
- **Hidden-state relative L2:** after every layer.
- **Propagation ratio:** `logit_rel_l2 / injected_rel_l2`. It is `null` when the denominator is 0. It is descriptive for this workload, not a property of the layer.

**Cost.** Simulated cycles use the `sim_` columns and measured time uses `wall_`. The two are unrelated and never combined.

## Run

```bash
uv run systolic-drift impact --revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2      # 60 interventions, 38 s, 1.1 GB
uv run systolic-drift impact --layers 15 --projections down_proj \
    --configs bf16in_bf16acc_ws,bf16in_bf16acc_os_seq
uv run python scripts/analyze_position_sensitivity.py results/model_impact/experiment_<id>   # position and depth analysis
```

Default workload: layers 0, 15, 29 x `q_proj`, `v_proj`, `o_proj`, `down_proj` x 5 configurations, on the 4 `smoke_v0_2` prompts (80 positions), batch size 1, no padding, no KV cache.

## Limits

- One projection per run. Every other operation runs in the FP32 backend.
- Llama family only, verified on SmolLM2-135M. CPU FP32 is validated by the full sweep. MPS was smoke-tested with one intervention. bf16 and fp16 model dtypes are accepted but not validated.
- Teacher-forced only, with no free-running generation.
- Four prompts cannot show that a configuration is safe in general. A no-flip result is a negative result for this workload only.
- The emulated projection is software, not an accelerator measurement.
