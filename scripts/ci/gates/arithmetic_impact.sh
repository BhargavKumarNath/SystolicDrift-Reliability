#!/usr/bin/env bash
# Gate: model-level impact of advanced arithmetic formats (18 configurations x q_proj, down_proj;
# 36 interventions per decoder layer shard).
# Usage: scripts/ci/gates/arithmetic_impact.sh RESULT_ROOT LAYER
#
# Calibration on the reference M1: (a) a second CPU process reproduced projection_metrics.csv,
# layer_propagation.csv and logits_metrics.json exactly; (b) the same 108 interventions on MPS
# moved projection error metrics by at most 8.9e-4 relative, logit rel L2 by at most 1.03e-2, mean
# KL by at most 2.3e-2 relative, and left flips and MAC / promotion / random-bit counts unchanged.
# FP64-accumulation rows have accumulation error exactly 0 on both backends; FP32-accumulation
# rows are at rounding level (<= 5.2e-7) and get an absolute bound. Bounds keep about a 5x margin.
source "$(dirname "$0")/_lib.sh"

REFERENCE=results/arithmetic_impact/experiment_20261129T004835Z_27af3df5/projection_metrics.csv
dir=$(result_dir "$1")
layer="$2"
cmp=(--reference "$REFERENCE" --candidate "$dir/projection_metrics.csv" --key intervention_id)
HOPPER="fp8t_hopper_nc16|fp8t_hopper_nc32|fp8t_hopper_nc64|fp8t_hopper_nc128|fp8t_hopper_nc256|fp8t_hopper_ncinf"
BF16ACC="bf16_bf16acc_seq_rne|bf16_bf16acc_seq_sr|bf16_bf16acc_seq_kahan|bf16_bf16acc_chunk16_rne"
FP64ACC="fp8t_fp64acc|bf16_fp64acc|fp8e4m3_fp64acc|mxfp8e4m3_fp64acc|mxfp4_fp64acc|nvfp4_fp64acc|nvfp4w2d_fp64acc"

check "Arithmetic formats (layer $layer): validity, 36 interventions, none skipped" \
  validity "$dir" '.interventions_skipped == 0 and .interventions_ok == 36'

compare --title "Arithmetic formats (layer $layer): errors, logit impact, flips, MACs" "${cmp[@]}" \
  --metric err_injected_perturbation_rel_l2=5e-3 \
  --metric err_input_quantization_error_rel_l2=5e-3 \
  --metric logit_logit_rel_l2=5e-2 --metric logit_kl_mean=1e-1:1e-9 \
  --metric logit_greedy_flip_count=0 --metric sim_num_macs=0

compare --title "Arithmetic formats (layer $layer): Hopper-inspired and BF16 accumulation error" \
  "${cmp[@]}" --where "config_label=$HOPPER|$BF16ACC" --metric err_accumulation_error_rel_l2=5e-3

compare --title "Arithmetic formats (layer $layer): Hopper-inspired promotion counts (exact)" \
  "${cmp[@]}" --where "config_label=$HOPPER" \
  --metric sim_promotions=0 --metric sim_promotion_fp32_adds=0 --metric sim_alignment_groups=0

compare --title "Arithmetic formats (layer $layer): FP64 accumulation (exactly zero)" \
  "${cmp[@]}" --where "config_label=$FP64ACC" --metric err_accumulation_error_rel_l2=0

compare --title "Arithmetic formats (layer $layer): FP32 accumulation (rounding level)" \
  "${cmp[@]}" --where config_label=bf16_fp32acc_seq_rne --metric err_accumulation_error_rel_l2=0:1e-6

finish
