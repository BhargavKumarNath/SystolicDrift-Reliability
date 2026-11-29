#!/usr/bin/env bash
# v1.0 conformance regression gate: compare a CPU conformance run against the committed canonical
# result. Usage: scripts/ci/check_conformance.sh REFERENCE_DIR CANDIDATE_DIR
#
# Calibration (M1, 2026-11-29): a second process and a --threads 1 run reproduced every CPU row
# of the canonical run bitwise. Cross-backend drift was taken from the canonical run's MPS paths
# (a different FP32 backend): FP32 paths moved by < 1e-5 in max |delta logp|; BF16 paths moved by
# 6.1% in mean |delta|, 2.6% in mean KL, 19% in max sequence delta and 1 greedy flip in 281.
# FP32 paths use absolute bounds about 10x their observed magnitude; reduced-precision and
# emulated paths use symmetric ratio bounds about 5x the observed deviation.
set -euo pipefail
ref="$1/comparisons.csv"
cand="$2/comparisons.csv"
cmp=(uv run python scripts/ci/compare_results.py --reference "$ref" --candidate "$cand" --key candidate)
status=0

"${cmp[@]}" --title "v1.0 conformance structure (exact)" \
  --metric valid=0 --metric device=0 --metric dtype=0 --metric prefill_chunk=0 --metric emulate=0 \
  --metric candidate_deterministic=0 --metric token_num_tokens=0 --metric seq_num_sequences=0 \
  --metric dist_num_positions=0 --metric token_non_finite_count=0 --metric dist_non_finite_count=0 || status=1

"${cmp[@]}" --title "v1.0 conformance, FP32 execution paths (absolute bounds)" \
  --where "candidate=decode|chunk8" \
  --metric token_delta_max_abs=0:1e-3 --metric token_delta_mean_abs=0:1e-4 \
  --metric token_delta_rms=0:2e-4 --metric seq_delta_max_abs=0:1e-3 \
  --metric dist_kl_mean=0:1e-8 --metric dist_kl_max=0:1e-6 --metric dist_logit_rel_l2=0:5e-5 \
  --metric dist_greedy_flip_count=0 --metric "token_frac_ratio_dev_gt_0.001=0" \
  --metric "token_frac_ratio_dev_gt_0.2=0" || status=1

"${cmp[@]}" --title "v1.0 conformance, reduced-precision and emulated paths (ratio bounds)" \
  --where "candidate=bf16|bf16_decode|fp16|emu_bf16_fp32acc|emu_bf16_bf16acc_chunk16" \
  --ratio token_delta_mean_abs=1.3 --ratio token_delta_rms=1.3 --ratio dist_kl_mean=1.3 \
  --ratio dist_logit_rel_l2=1.1 --ratio token_delta_max_abs=2 --ratio seq_delta_max_abs=2 \
  --ratio dist_kl_max=2 --metric dist_greedy_flip_count=0:6 \
  --metric "token_frac_ratio_dev_gt_0.01=0:0.15" --metric "token_frac_ratio_dev_gt_0.2=0:0.03" || status=1
exit "$status"
