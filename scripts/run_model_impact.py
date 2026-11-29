"""Run the v0.2 / v0.4 model-level numerical impact experiment (same as ``systolic-drift impact``).

Thin wrapper kept for existing commands, CI and recorded manifests. The implementation is
``systolic_drift.cli.impact``; ``systolic-drift impact --help`` lists the same options.
Defaults write under this repository (``results/model_impact``).
"""

from pathlib import Path

from systolic_drift.cli import impact

REPO_ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    raise SystemExit(impact.main(output_root=REPO_ROOT / "results" / "model_impact"))
