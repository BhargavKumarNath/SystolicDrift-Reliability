#!/usr/bin/env bash
# Gate: seeded matmul-level study of block-scaled formats and accumulators (NumPy only, no model).
# Usage: scripts/ci/gates/arithmetic_study.sh RESULT_ROOT
#
# Calibration on the reference M1: a second process reproduced study.csv byte for byte.
# Quantisation and the emulated accumulators are element-wise NumPy (the Hopper group sum is
# exact), so only the FP64 BLAS reference products can move across platforms, at last-bit level.
# Error metrics therefore use rtol 1e-6 plus atol 1e-12 (rows whose reference error is exactly 0);
# counts, labels and configuration columns are exact.
source "$(dirname "$0")/_lib.sh"

REFERENCE=results/arithmetic_study/experiment_20261203T214414Z_202f47d1/study.csv
cmp=(--reference "$REFERENCE" --candidate "$(result_dir "$1")/study.csv" --key row_id --require-all)

compare --title "Arithmetic study: error metrics (near exact)" "${cmp[@]}" \
  --metric operand_a_rel_l2=1e-6:1e-12 --metric operand_a_rel_l2_non_outlier=1e-6:1e-12 \
  --metric quant_rel_l2=1e-6:1e-12 --metric accum_rel_l2=1e-6:1e-12 \
  --metric total_rel_l2=1e-6:1e-12 --metric accum_max_norm_rel=1e-6:1e-12

compare --title "Arithmetic study: counts and labels (exact)" "${cmp[@]}" \
  --metric operand_a_saturated_fraction=0 --metric num_macs=0 --metric promotions=0 \
  --metric promotions_per_mac=0 --metric adds_per_mac=0 --metric standard_format=0

finish
