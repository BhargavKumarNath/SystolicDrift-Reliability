#!/usr/bin/env bash
# Gate: selective-precision mitigation plans over all 210 decoder projections, one strategy family
# per call (CI runs the whole experiment once and calls this for each family).
# Usage: scripts/ci/gates/selective_precision.sh RESULT_ROOT FAMILY
#
# Calibration on the reference M1:
# (a) a second CPU process, run as three single-family runs, reproduced every non-wall-clock cell
#     of plans.csv, sensitivity.csv, selections.csv and unit_metrics.csv exactly (0 of about 203k
#     cells differ), so families are independent and same-platform repeats are bitwise;
# (b) the whole experiment on MPS left every cost column, unit count, overridden-unit digest,
#     budget selection and all 840 single-projection flip counts unchanged. Whole-model plan
#     metrics are chaotic under that perturbation (with all 210 projections rounding activations
#     to BF16, FP32-level input differences flip rounding decisions and the flips cascade): max
#     ratio max(c,r)/min(c,r) for calibration plans was mean KL 1.414, logit rel L2 1.218, median
#     local errors <= 1.010; selections KL 1.031, held-out KL 1.865, held-out flip rate +-1 flip.
#     Plan flip counts moved by up to 4 of 80 and FP8 frontier membership changed (its plans are
#     within prompt noise), so neither is gated; held-out outcomes are gated through selections.
#
# Calibration on the GitHub runner (macos-15-arm64 20261123; two runs bitwise identical to each
# other in every CSV), against the M1 reference:
# - budget selections (plan, cost, held-out verdict) unchanged in all three families;
# - ranked plans: one unit swaps at the k boundary in 3 bf16-accumulation plans (single-unit KL
#   differs by 0.03% to 1.2% between the swapped units), changing the overridden-unit digest and,
#   for one plan, cost_overridden_mac_fraction by 0.9%. Ranked-plan unit sets are therefore not
#   compared across platforms; check_plan_selection.py checks that every ranked plan follows from
#   the run's own sensitivity ranking;
# - noise-floor plan median injected error 3.13e-7 vs 4.23e-7 (FP32 rounding level), so its ratio
#   floor is 1e-6; every other plan's median injected error is >= 1e-4;
# - single-projection profiles: max ratio KL 1.229, logit rel L2 1.241, local errors 1.0102 (all in
#   bf16-accumulation), larger than the MPS perturbation. Bounds keep a 4x to 5x margin.
# Ratio bounds use --ratio (symmetric, bounded below). Wall-clock columns are never compared.
source "$(dirname "$0")/_lib.sh"

REFERENCE=results/mitigation/experiment_20261129T081501Z_cbab3aae
dir=$(result_dir "$1")
family="$2"
plans=(--reference "$REFERENCE/plans.csv" --candidate "$dir/plans.csv"
  --key plan_id,prompt_set --require-all --where prompt_set=calibration)
structure=(--metric kind=0 --metric k=0 --metric base_config=0 --metric upgrade_config=0
  --metric units_in_scope=0 --metric units_overridden=0)

check "Selective precision ($family): validity, full decoder scope, nothing skipped" \
  validity "$dir" '(.skipped | length) == 0 and .scope_units == 210 and .full_decoder_coverage == true'

compare --title "Selective precision ($family): uniform and noise-floor plans, structure and cost (exact)" \
  "${plans[@]}" --where "family=$family|reference" --where "kind=uniform|noise_floor" \
  "${structure[@]}" --metric overridden_units_digest=0 \
  --metric cost_total_num_macs=0 --metric cost_total_activation_storage_bits=0 \
  --metric cost_total_acc_adds=0 --metric cost_total_acc_add_bits=0 \
  --metric cost_total_promotion_fp32_adds=0 --metric cost_total_random_bits=0 \
  --metric cost_total_weight_storage_bits=0 --metric cost_total_weight_params=0 \
  --metric cost_total_outputs=0 --metric cost_weight_bits_per_param=0 \
  --metric cost_acc_add_bits_per_mac=0 --metric cost_acc_state_bits_per_output=0 \
  --metric cost_promotion_fp32_adds_per_mac=0 --metric cost_random_bits_per_mac=0 \
  --metric cost_overridden_mac_fraction=0

compare --title "Selective precision ($family): ranked plans, ranking-independent structure (exact)" \
  "${plans[@]}" --where "family=$family" --where "kind=selective|reverse_control" \
  "${structure[@]}" \
  --metric cost_total_num_macs=0 --metric cost_total_weight_params=0 --metric cost_total_outputs=0

check "Selective precision ($family): ranked plans follow the run's own sensitivity ranking" \
  uv run python scripts/ci/check_plan_selection.py "$dir"

compare --title "Selective precision ($family): whole-model plan accuracy (ratio bounds)" \
  "${plans[@]}" --where "family=$family|reference" \
  --ratio logit_kl_mean=4 --ratio logit_logit_rel_l2=2.5 \
  --ratio err_injected_rel_l2_median=1.1:1e-6 \
  --ratio err_quantization_rel_l2_median=1.1:1e-12 \
  --ratio err_accumulation_rel_l2_median=1.1:1e-12

compare --title "Selective precision ($family): single-projection sensitivity profiles" \
  --reference "$REFERENCE/sensitivity.csv" --candidate "$dir/sensitivity.csv" \
  --key family,base_config,unit --require-all --where "family=$family" \
  --metric num_macs=0 --metric greedy_flip_count=0 --metric upstream_unchanged=0 \
  --ratio kl_mean=2:1e-12 --ratio logit_rel_l2=2 \
  --ratio injected_rel_l2=1.05:1e-12 --ratio quantization_rel_l2=1.05:1e-12 \
  --ratio accumulation_rel_l2=1.05:1e-12

compare --title "Selective precision ($family): budget selections and held-out validation" \
  --reference "$REFERENCE/selections.csv" --candidate "$dir/selections.csv" \
  --key family,budget --require-all --where "family=$family" \
  --metric plan_id=0 --metric cost_axis=0 --metric cost=0 --metric max_kl_mean=0 \
  --metric max_flip_rate=0 --metric greedy_flip_rate=0 --metric holdout_satisfied=0 \
  --metric holdout_greedy_flip_rate=0:0.062 \
  --ratio kl_mean=1.2 --ratio holdout_kl_mean=6

finish
