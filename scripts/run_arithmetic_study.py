"""Run the v0.4 matmul-level arithmetic study (same as ``systolic-drift study``).

Thin wrapper kept for existing commands, CI and recorded manifests. The implementation is
``systolic_drift.cli.study``; ``systolic-drift study --help`` lists the same options.
Defaults write under this repository (``results/arithmetic_study``).
"""

from pathlib import Path

from systolic_drift.cli import study

REPO_ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    raise SystemExit(study.main(output_root=REPO_ROOT / "results" / "arithmetic_study"))
