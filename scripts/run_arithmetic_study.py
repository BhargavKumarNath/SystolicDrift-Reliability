"""Run the v0.4 matmul-level arithmetic study (NumPy only, synthetic, offline).

    uv run python scripts/run_arithmetic_study.py
    uv run python scripts/run_arithmetic_study.py --output-root out/study --no-figures

Writes ``<output-root>/experiment_<id>/`` with manifest.json, study.csv, summary.json, report.md
and figures. See docs/ARITHMETIC_MODELS.md.
"""

import argparse
import hashlib
import json
import platform
import shlex
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from systolic_drift.arithmetic_study import (
    StudySpec,
    run_arithmetic_study,
    write_study_artifacts,
)
from systolic_drift.experiment import git_state, package_version

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--output-root", type=Path, default=REPO_ROOT / "results" / "arithmetic_study"
    )
    p.add_argument("--no-figures", action="store_true")
    args = p.parse_args()

    spec = StudySpec(seed=args.seed)
    t0 = time.perf_counter()
    rows = run_arithmetic_study(spec)
    elapsed = time.perf_counter() - t0

    environment = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "numpy": np.__version__,
        "systolic_drift_version": package_version(),
        "git": git_state(),
        "measured_wall_time_s": round(elapsed, 3),
    }
    digest = hashlib.sha256(
        json.dumps(asdict(spec), sort_keys=True, default=str).encode()
    ).hexdigest()[:8]
    exp_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{digest}"
    out = write_study_artifacts(
        rows,
        spec,
        environment,
        args.output_root,
        exp_id,
        command=shlex.join(["python", *sys.argv]),
        make_figures=not args.no_figures,
    )
    print(f"{len(rows)} rows in {elapsed:.1f}s -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
