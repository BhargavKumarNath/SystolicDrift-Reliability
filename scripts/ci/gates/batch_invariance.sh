#!/usr/bin/env bash
# Gate: inference batch invariance (CPU, FP32, batch size / composition / padding / prefill chunks).
# Usage: scripts/ci/gates/batch_invariance.sh RESULT_ROOT
#
# Calibration on the M1 that produced the reference: (a) a second process reproduced all 200
# per-request logit SHA-256 digests and every metric exactly; (b) 1 thread instead of 4 changed
# nothing; (c) the same experiment on MPS changed 35/132 bitwise-equality outcomes while magnitudes
# stayed small: |d logit_max_abs_error| <= 3.24e-4, |d logit_rel_l2| <= 5.0e-6,
# |d kl_mean| <= 1.7e-10, |d kl_max| <= 3.2e-9, flips 0. Magnitude bounds are ~10x (c) and absolute
# (the reference value is often exactly 0). Flips are exact: the smallest reference top-1/top-2
# margin (8.0e-3) is 14x the largest observed logit deviation (5.6e-4).
#
# The bitwise structure depends on the platform's BLAS/SDPA kernels. On the GitHub runner
# (macos-15-arm64) validity and magnitudes pass against the M1 reference, 32/132 bitwise outcomes
# differ, and two runner runs agree bitwise, so the structure is gated against the runner reference
# in results/ci_reference/macos-15-arm64/batch_invariance (see its PROVENANCE.md). The comparison
# with the M1 reference is reported, not gated.
source "$(dirname "$0")/_lib.sh"

REFERENCE=results/batch_invariance/experiment_20261128T234128Z_0e3dd5d7
RUNNER_REFERENCE=results/ci_reference/macos-15-arm64/batch_invariance
dir=$(result_dir "$1")
by_id=(--key comparison_id --require-all)

check "Batch invariance: validity (determinism, revisit, trace controls)" \
  validity "$dir" '.attribution_status.trace_control_failures == 0'

compare --title "Batch invariance: deviation magnitudes and flips" \
  --reference "$REFERENCE/comparisons.csv" --candidate "$dir/comparisons.csv" "${by_id[@]}" \
  --metric logit_max_abs_error=0:3.3e-3 --metric logit_rel_l2=0:5e-5 \
  --metric kl_mean=0:2e-9 --metric kl_max=0:3.2e-8 \
  --metric greedy_flip_count=0 --metric num_positions=0 --metric non_finite_count=0

compare --title "Batch invariance: bitwise structure (runner reference, exact)" \
  --reference "$RUNNER_REFERENCE/comparisons.csv" --candidate "$dir/comparisons.csv" "${by_id[@]}" \
  --metric bitwise_equal=0 --metric positions_differing=0

compare --title "Batch invariance: first source operation (runner reference, exact)" \
  --reference "$RUNNER_REFERENCE/attribution.csv" --candidate "$dir/attribution.csv" "${by_id[@]}" \
  --metric first_source_op=0 --metric trace_control_passed=0

compare --title "Batch invariance: kernel probe (runner reference, exact)" \
  --reference "$RUNNER_REFERENCE/kernel_probe.csv" --candidate "$dir/kernel_probe.csv" \
  --key module,rows --require-all --metric bitwise_equal=0

report --title "Batch invariance: bitwise structure vs M1 reference (report only)" \
  --reference "$REFERENCE/comparisons.csv" --candidate "$dir/comparisons.csv" "${by_id[@]}" \
  --metric bitwise_equal=0 --metric positions_differing=0

finish
