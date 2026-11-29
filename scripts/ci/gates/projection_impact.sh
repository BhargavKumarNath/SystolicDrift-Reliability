#!/usr/bin/env bash
# Gate: single-projection precision impact (20 interventions per decoder layer shard).
# Usage: scripts/ci/gates/projection_impact.sh RESULT_ROOT LAYER
#
# Calibrated by comparing a CPU and an MPS run of the same interventions on the reference M1 (a
# different FP32 backend): drift <= 8.9e-4 relative for projection error metrics and <= 7e-3 for
# logit metrics; flip counts and simulated cycles identical. Bounds keep a 5x to 10x margin;
# FP32-rounding-level metrics use absolute bounds.
source "$(dirname "$0")/_lib.sh"

REFERENCE=results/model_impact/experiment_20261128T150446Z_cd7dfd45/projection_metrics.csv
dir=$(result_dir "$1")
layer="$2"
cand="$dir/projection_metrics.csv"
cmp=(--reference "$REFERENCE" --candidate "$cand" --key intervention_id)

check "Projection impact (layer $layer): validity, 20 interventions, none skipped" \
  validity "$dir" '.interventions_skipped == 0 and .interventions_ok == 20'

compare --title "Projection impact (layer $layer): reduced-precision interventions" "${cmp[@]}" \
  --where "config_label=bf16in_fp32acc_ws|bf16in_bf16acc_ws|bf16in_bf16acc_os_seq|fp8e4m3in_fp32acc_ws" \
  --metric err_injected_perturbation_rel_l2=5e-3 \
  --metric err_input_quantization_error_rel_l2=5e-3 \
  --metric logit_logit_rel_l2=5e-2 --metric logit_kl_mean=5e-2 \
  --metric logit_greedy_flip_count=0 --metric sim_total_cycles=0 --metric sim_num_macs=0

compare --title "Projection impact (layer $layer): BF16 accumulation error" "${cmp[@]}" \
  --where "config_label=bf16in_bf16acc_ws|bf16in_bf16acc_os_seq" \
  --metric err_accumulation_error_rel_l2=5e-3

compare --title "Projection impact (layer $layer): FP32 accumulation error (absolute)" "${cmp[@]}" \
  --where "config_label=bf16in_fp32acc_ws|fp8e4m3in_fp32acc_ws" \
  --metric err_accumulation_error_rel_l2=0:1e-6

compare --title "Projection impact (layer $layer): noise floor at rounding level" "${cmp[@]}" \
  --where config_label=fp32in_fp64acc_ws \
  --metric err_injected_perturbation_rel_l2=0:2e-6 --metric logit_kl_mean=0:1e-9 \
  --metric logit_greedy_flip_count=0

finish
