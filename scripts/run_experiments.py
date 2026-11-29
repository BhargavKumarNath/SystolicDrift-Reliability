"""Run the v0.1 controlled ablation grid (same as ``systolic-drift ablation``).

Thin wrapper kept for existing commands, CI and recorded manifests. The implementation is
``systolic_drift.cli.ablation``; ``systolic-drift ablation --help`` lists the same options.
Defaults write under this repository (``results/``).
"""

from pathlib import Path

from systolic_drift.cli import ablation

REPO_ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    raise SystemExit(ablation.main(output_dir=REPO_ROOT / "results"))
