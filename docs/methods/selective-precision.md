# Method: selective precision

Given a declared error budget, which evaluated execution plan is cheapest under an analytical cost model? When is it worth upgrading only the most sensitive projections, or changing the reduction schedule?

Results: [findings/selective-precision.md](../findings/selective-precision.md).

## Execution plans

The single-projection experiments leave most of the model native. Selective precision needs a cheap configuration almost everywhere and a better one on a few projections, so `systolic_drift.plans` provides plans:

- A **scope** is a set of `ProjectionUnit`s (layer x `q/k/v/o/gate/up/down`). The default scope is every decoder projection of SmolLM2-135M (30 x 7 = 210).
- An `ExecutionPlan` gives every unit in scope a `base` configuration plus optional per-unit `overrides`. Every unit in scope is replaced in the same forward pass, each by the standard `LinearIntervention` hook.
- A one-unit plan reproduces the single-projection experiment exactly (`tests/test_plans.py::test_single_unit_plan_equals_v02_single_intervention`).
- Plans accept `EmulatorConfig` only. A `SystolicConfig` is rejected.
- A partial scope (`--layers`, `--projections`) is labelled `PARTIAL coverage` in every report.

## Strategy families

Each family fixes the operand format, so only one variable changes inside it.

| Family | Fixed | Varied | Primary cost axis |
| --- | --- | --- | --- |
| `bf16-accumulation` | BF16 operands | BF16 sequential, BF16 chunked (16), BF16 + Kahan, FP32, FP64 (floor) | `acc_add_bits_per_mac` |
| `fp8-promotion` | Per-tensor FP8 E4M3 operands | Hopper-inspired with `N_C` in {32, 128, inf}, FP64 (floor) | `acc_add_bits_per_mac` |
| `weight-format` | BF16 activations, FP64 accumulation | Weights MXFP4, NVFP4, MXFP8 E4M3, BF16 | `weight_bits_per_param` |

FP64 entries are references, not candidate strategies. They show how much deviation the operand format causes alone.

Selective sweeps:

| Family | Base (every unit) | Upgrade (top-k) | k | Reverse-control k |
| --- | --- | --- | --- | --- |
| `bf16-accumulation` | BF16 sequential | FP32 accumulator | 1, 2, 4, 8, 16, 32, 64, 128 | 4, 16, 64 |
| `bf16-accumulation` | BF16 chunked (16) | FP32 accumulator | 2, 8, 32 | none |
| `fp8-promotion` | `N_C` = inf | `N_C` = 128 | 4, 16, 64 | none |
| `weight-format` | MXFP4 weights | MXFP8 E4M3 weights | 1, 2, 4, 8, 16, 32, 64 | 4, 16, 64 |

Any k at or above the scope size is dropped (that case is the uniform plan) and recorded in `plans.json` as `dropped_ks`.

## Procedure

1. **Determinism.** The unmodified model runs twice on the calibration and held-out prompts. Logits and hidden states must be bitwise equal.
2. **Plan control.** Every unit is hooked at once in control mode. Logits and hidden states must equal the baseline bitwise. If step 1 or 2 fails, no plan runs.
3. **Noise floor.** `reference.uniform.fp32_fp64acc` replaces every unit with FP32 operands and FP64 accumulation. Its deviation is the backend's own FP32 rounding, below which plans are indistinguishable from the baseline.
4. **Sensitivity profiling.** For each sweep base, every unit is replaced alone, and its mean KL on the calibration prompts is recorded. That is 4 bases x 210 = 840 runs. Units are ranked most sensitive first, with ties broken by layer and then projection. The ranking is a heuristic: plans are always evaluated end to end, never predicted.
5. **Selective plans and reverse controls.** `most{k}` upgrades the k highest-ranked units, and `least{k}` the k lowest. Comparing the two at equal k measures the value of the ranking.
6. **Repeatability.** The first plan is re-run with freshly built hooks and must be bitwise identical.
7. **Upstream check.** Hidden states before the first emulated layer must be bitwise unchanged.
8. **Pareto frontier.** Per family, over (cost, mean KL) on the calibration prompts, both minimised. A frontier is also reported for each secondary cost axis.
9. **Budget selection.** For each budget, pick the cheapest evaluated plan within the KL and flip-rate limits. Ties go to the lower KL, then the plan id. This is the cheapest plan among those measured, not an optimum over 2^210 assignments.
10. **Held-out validation.** Every primary-frontier plan and every selection is re-run on held-out prompts, against its own held-out baseline. Held-out prompts share no id or text hash with calibration. Nothing is re-selected on held-out data.

## Error budgets

`pareto.DEFAULT_BUDGETS` was declared before the canonical run and was not changed afterwards.

| Budget | Mean KL(P_baseline \|\| P_plan) | Greedy flip rate |
| --- | --- | --- |
| `loose` | <= 1e-2 nats | <= 5% |
| `moderate` | <= 1e-3 | <= 2.5% |
| `strict` | <= 1e-4 | 0 |

With 80 calibration positions, flip-rate resolution is 1.25%. Custom budgets use `--budget LABEL:MAX_KL_MEAN:MAX_FLIP_RATE`.

## Cost model

`cost.matmul_cost(config, m, k, n)` returns exact counts. Plan totals sum over units and calls.

| Quantity | Definition |
| --- | --- |
| `acc_add_bits_per_mac` | Every accumulator add weighted by its significand width, divided by MACs. Widths: BF16 8, FP16 11, FP32 24, FP64 53, Hopper inner 14, each FP32 promotion 24. Kahan is 4 adds per term. Chunking adds one add per chunk |
| `acc_state_bits_per_output` | Accumulator register bits per output: one register in the storage width, two for Kahan and chunked. Hopper is 14 bits plus a 32-bit FP32 register |
| `promotion_fp32_adds_per_mac` | `ceil(K / N_C)` per output, divided by MACs |
| `weight_bits_per_param` | Stored bits including every block scale. MXFP4 4.25, MXFP8 8.25, NVFP4 4.5 plus the tensor scale, BF16 16 |
| `random_bits_per_mac` | 16 per stochastic rounding |

Assumptions:
- Adder cost is linear in significand width. Alignment shifters, normalisation and pipelining are not modelled. A storage-width proxy (BF16 16, FP32 32) gives the same ordering: BF16 < chunked BF16 < FP32 < BF16 + Kahan.
- Multipliers are not costed. The operands are fixed within a family, and weight-only formats are usually dequantised before the multiply.
- There are no simulated cycles. The cycle model does not depend on accumulator precision, so it cannot separate these strategies.
- `wall_*` is the NumPy emulator on the M1, not a hardware overhead. It is never gated.

## Run

```bash
uv run systolic-drift mitigate --revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2   # 3 families, 210 projections: 32 min, 1.8 GB
uv run systolic-drift mitigate --families weight-format                             # one family, as each CI shard
uv run systolic-drift mitigate --families bf16-accumulation --layers 0,29           # PARTIAL coverage, minutes
uv run systolic-drift mitigate --budget tight:1e-5:0 --budget relaxed:5e-2:0.1
```

Calibration uses `smoke_v0_2` (4 prompts, 80 positions). Held-out uses `batch_v0_3` minus the 4 shared ids (4 prompts, 81 positions).

## Limits

- Four calibration and four held-out prompts. One flip moves the flip rate by 1.25%.
- The search covers a designed set of uniform, top-k and bottom-k plans, not the full assignment space.
- Ranking is single-projection on the base configuration. Interactions appear only through end-to-end evaluation.
- Not emulated: attention products, softmax, norms, embeddings, the LM head.
- One 135M model with an FP32 baseline on CPU, measured on teacher-forced next-token logits. No task metric.
