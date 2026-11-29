"""Run the v0.3 batch-invariance experiment (same as ``systolic-drift batch-audit``).

Thin wrapper kept for existing commands, CI and recorded manifests. The implementation is
``systolic_drift.cli.batch_audit``; ``systolic-drift batch-audit --help`` lists the same options.
Defaults write under this repository (``results/batch_invariance``).
"""

from pathlib import Path

from systolic_drift.cli import batch_audit

REPO_ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    raise SystemExit(
        batch_audit.main(output_root=REPO_ROOT / "results" / "batch_invariance")
    )
