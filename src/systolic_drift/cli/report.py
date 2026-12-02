"""``systolic-drift report``: render a result directory as one self-contained HTML file (v1.1).

    systolic-drift report systolic-drift-results/demo/experiment_<id>
    systolic-drift report results/conformance/experiment_<id> --out conformance.html

Works on the result directories of ``audit``, ``batch-audit``, ``impact``, ``mitigate``,
``study`` and ``demo``. The HTML embeds every figure as base64 and the key tables, the manifest
summary, the recorded command and the reproduce command, with the "software emulation, not
hardware" disclaimer. It loads nothing from the network (no CDN, fonts or scripts). The default
output is ``<result-dir>/report.html``. No model is loaded and the result directory is only read.
"""

import argparse
from collections.abc import Sequence
from pathlib import Path

from systolic_drift.errors import UsageError, user_input

NAME = "report"
SUMMARY = "render a result directory as one self-contained HTML file (v1.1)"


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("result_dir", type=Path, help="result directory with manifest.json")
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output file (default <result-dir>/report.html)",
    )


def run(
    args: argparse.Namespace, argv: Sequence[str] | None
) -> tuple[int, Path | None]:
    from systolic_drift.html_report import write_html_report

    if not (args.result_dir / "manifest.json").is_file():
        raise UsageError(
            f"{args.result_dir} has no manifest.json; pass a result directory"
        )
    with user_input():
        out = write_html_report(
            args.result_dir, args.out, shown_dir=str(args.result_dir)
        )
    print(f"HTML report: {out} ({out.stat().st_size / 1024:.0f} KB)")
    return 0, None
