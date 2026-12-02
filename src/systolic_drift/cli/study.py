"""``systolic-drift study``: the v0.4 matmul-level arithmetic study (NumPy only, offline).

    systolic-drift study
    systolic-drift study --output-root out/study --no-figures

Writes ``<output-root>/experiment_<id>/`` with manifest.json, study.csv, summary.json, report.md
and figures. See docs/methods/arithmetic-formats.md.
"""

import argparse
import hashlib
import json
import platform
import shlex
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from systolic_drift.cli._common import (
    DEFAULT_RESULTS_DIR,
    add_html_arg,
    announce_outputs,
)

NAME = "study"
SUMMARY = "v0.4 seeded matmul study of formats, accumulators and K-tile interaction"


def add_arguments(p: argparse.ArgumentParser, output_root: Path) -> None:
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-root", type=Path, default=output_root)
    p.add_argument("--no-figures", action="store_true")
    add_html_arg(p)


def run(
    args: argparse.Namespace, argv: Sequence[str] | None
) -> tuple[int, Path | None]:
    from systolic_drift.arithmetic_study import (
        StudySpec,
        run_arithmetic_study,
        write_study_artifacts,
    )
    from systolic_drift.experiment import git_state, package_version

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
    shown = (
        shlex.join(["python", *sys.argv])
        if sys.argv and sys.argv[0].endswith(".py")
        else shlex.join(["systolic-drift", NAME, *(argv or [])])
    )
    out = write_study_artifacts(
        rows,
        spec,
        environment,
        args.output_root,
        exp_id,
        command=shown,
        make_figures=not args.no_figures,
    )
    print(f"{len(rows)} rows in {elapsed:.1f}s")
    announce_outputs(out, args.html)
    return 0, out


def main(
    argv: Sequence[str] | None = None,
    output_root: Path = DEFAULT_RESULTS_DIR / "arithmetic_study",
    prog: str | None = None,
) -> int:
    p = argparse.ArgumentParser(
        prog=prog, description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    add_arguments(p, output_root)
    return run(p.parse_args(argv), argv)[0]
