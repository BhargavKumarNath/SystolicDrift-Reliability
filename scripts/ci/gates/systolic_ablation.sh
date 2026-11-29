#!/usr/bin/env bash
# Gate: systolic-array dataflow ablation (144 configurations on SmolLM2 layer-15 projections).
# Usage: scripts/ci/gates/systolic_ablation.sh RESULT_ROOT
#
# Calibrated on the GitHub runner (macos-15-arm64 20261123, two bitwise-identical runs): its FP32
# layer-15 activations differ from the M1 reference at rounding level (FP8-input e2e error moves
# <= 2.9e-6 relative), which flips a few BF16 input roundings. Worst observed relative shift on
# narrow-accumulator rows: rel_l2 1.13e-2, max_abs 7.97e-2, top1p 8.96e-2 (tail statistics of one
# 8x8 attn_q_proj FP16 row), e2e 1.45e-3. Bounds keep a 3x to 7x margin; switching the accumulator
# format moves these metrics by >= 5.4x. Simulated cost (cycles, loads, drains, tiles) is exact.
source "$(dirname "$0")/_lib.sh"

REFERENCE=results/ablation_summary.csv
cand="$(result_dir "$1")/ablation_summary.csv"
key=(--key layer,input_dtype,array_size,dataflow,loop_order,acc_dtype)

compare --title "Systolic array: FP16/BF16 accumulators (relative)" \
  --reference "$REFERENCE" --candidate "$cand" "${key[@]}" --where "acc_dtype=fp16|bf16" \
  --metric rel_l2_error=5e-2 --metric max_abs_error=2.5e-1 --metric top1p_rel_l2=2.5e-1 \
  --metric e2e_rel_l2_error=1e-2

compare --title "Systolic array: FP32 accumulators (rounding level, absolute)" \
  --reference "$REFERENCE" --candidate "$cand" "${key[@]}" --where acc_dtype=fp32 \
  --metric rel_l2_error=0:1e-6 --metric e2e_rel_l2_error=1e-2

compare --title "Systolic array: simulated execution cost (exact)" \
  --reference "$REFERENCE" --candidate "$cand" "${key[@]}" --require-all \
  --metric total_cycles=0 --metric weight_loads=0 --metric output_drains=0 \
  --metric num_tiles=0 --metric addition_order_tag=0 --metric non_finite_count=0

finish
