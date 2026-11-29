# Shared helpers for the numerical-regression gates (sourced, not executed).
#
# Every gate runs all of its checks, even after a failure, so one CI run reports every broken
# check. Each check prints a Markdown section; compare_results.py also appends its table to
# $GITHUB_STEP_SUMMARY. The gate exits 1 if any gating check failed.
set -uo pipefail

status=0

# The experiment directory under a run's output root. Commands that write their CSVs directly
# into the output root (the systolic ablation) are returned unchanged.
result_dir() {
  local d
  d=$(ls -d "$1"/experiment_* 2>/dev/null | head -n 1)
  echo "${d:-$1}"
}

_summary() {
  if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then echo "$1" >> "$GITHUB_STEP_SUMMARY"; fi
}

# Gating comparison against a reference CSV (see scripts/ci/compare_results.py).
compare() {
  uv run python scripts/ci/compare_results.py "$@" || status=1
}

# Informational comparison: printed and summarised, never fails the gate.
report() {
  uv run python scripts/ci/compare_results.py "$@" || true
}

# Gating shell check: check "title" command [args...]
check() {
  local title="$1"
  shift
  echo "### $title"
  if "$@"; then
    echo "PASS"
    _summary "### $title: PASS"
  else
    echo "FAIL"
    _summary "### $title: FAIL"
    status=1
  fi
}

# Every entry of .checks in summary.json is true, plus an optional extra jq condition.
validity() {
  local summary="$1/summary.json" extra="${2:-true}"
  jq '.checks' "$summary" && jq -e "(.checks | to_entries | all(.value == true)) and ($extra)" "$summary" > /dev/null
}

finish() {
  exit "$status"
}
