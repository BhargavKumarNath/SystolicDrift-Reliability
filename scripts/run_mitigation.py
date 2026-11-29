"""Run the v0.5 mitigation experiment (same as ``systolic-drift mitigate``).

Thin wrapper kept for existing commands, CI and recorded manifests. The implementation is
``systolic_drift.cli.mitigate``; ``systolic-drift mitigate --help`` lists the same options.
Defaults write under this repository (``results/mitigation``).
"""

from pathlib import Path

from systolic_drift.cli import mitigate

REPO_ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    raise SystemExit(mitigate.main(output_root=REPO_ROOT / "results" / "mitigation"))
