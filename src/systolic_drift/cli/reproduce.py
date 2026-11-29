"""``systolic-drift reproduce`` and ``systolic-drift diff``: re-run and compare result directories.

``reproduce`` reads ``manifest.json`` of a result directory, reconstructs the recorded command
(the structured ``invocation`` written since v1.0, or the ``python scripts/run_*.py ...`` string
recorded by v0.2 to v0.5), pins the model revision the manifest resolved if the command did not
pin one, writes into a new output root, and optionally diffs the new results with the original.
Arguments after ``--`` are appended, so they override recorded options (argparse keeps the last
value), for example ``-- --device mps`` to repeat a CPU experiment on MPS.

``diff`` compares every top-level CSV of two result directories row by row. Numeric cells are
compared with ``|a - b| <= atol + rtol * |a|`` (NaN equals NaN); other cells must match exactly.
Columns that hold measured wall-clock time or run identity are skipped unless requested, because
they legitimately differ between runs.
"""

import argparse
import csv
import json
import math
import shlex
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

NAME = "reproduce"
SUMMARY = (
    "re-run an experiment from its manifest.json (optionally diff with the original)"
)
DIFF_NAME = "diff"
DIFF_SUMMARY = "compare the CSV metrics of two result directories"

LEGACY_SCRIPTS = {
    "run_model_impact.py": "impact",
    "run_batch_invariance.py": "batch-audit",
    "run_mitigation.py": "mitigate",
    "run_arithmetic_study.py": "study",
}
_SKIP_SUBSTRINGS = ("wall", "elapsed")
_SKIP_COLUMNS = {"experiment_id", "time_s", "wall_time_sec"}


def _notes(manifest: dict[str, Any]) -> dict[str, Any]:
    spec = manifest.get("spec")
    if isinstance(spec, dict) and isinstance(spec.get("notes"), dict):
        return spec["notes"]
    return {"command": manifest["command"]} if "command" in manifest else {}


def recorded_invocation(manifest: dict[str, Any]) -> tuple[str, list[str]]:
    """``(subcommand, argv)`` recorded in a manifest; raises ``ValueError`` if unknown."""
    notes = _notes(manifest)
    inv = notes.get("invocation")
    if isinstance(inv, dict) and isinstance(inv.get("subcommand"), str):
        return inv["subcommand"], [str(a) for a in inv.get("argv", [])]
    command = notes.get("command")
    if not isinstance(command, str):
        # A malformed manifest is a data error, not a programming type error.
        raise ValueError(  # noqa: TRY004
            "manifest records no command (notes.command / notes.invocation)"
        )
    tokens = shlex.split(command)
    if tokens and tokens[0] == "systolic-drift" and len(tokens) >= 2:
        return tokens[1], tokens[2:]
    if len(tokens) >= 2 and tokens[0].startswith("python"):
        script = Path(tokens[1]).name
        if script in LEGACY_SCRIPTS:
            return LEGACY_SCRIPTS[script], tokens[2:]
    raise ValueError(f"cannot map recorded command to a subcommand: {command!r}")


def _strip_option(argv: list[str], option: str) -> list[str]:
    out, skip = [], False
    for a in argv:
        if skip:
            skip = False
            continue
        if a == option:
            skip = True
            continue
        if a.startswith(option + "="):
            continue
        out.append(a)
    return out


def reproduction_argv(
    manifest: dict[str, Any], output_root: Path, overrides: Sequence[str]
) -> tuple[str, list[str]]:
    command, argv = recorded_invocation(manifest)
    argv = _strip_option(argv, "--output-root")
    revision = (manifest.get("model") or {}).get("resolved_revision")
    has_revision = any(a == "--revision" or a.startswith("--revision=") for a in argv)
    if revision and not has_revision:
        argv += ["--revision", str(revision)]
    return command, [*argv, "--output-root", str(output_root), *overrides]


# --------------------------------------------------------------------------------------------
# diff
# --------------------------------------------------------------------------------------------


def _skip(column: str, include_wall: bool) -> bool:
    if include_wall:
        return column == "experiment_id"
    low = column.lower()
    return column in _SKIP_COLUMNS or any(s in low for s in _SKIP_SUBSTRINGS)


def _as_float(text: str) -> float | None:
    if text == "":
        return None
    try:
        return float(text)
    except ValueError:
        return None


def diff_csv(
    a: Path, b: Path, rtol: float, atol: float, include_wall: bool
) -> dict[str, Any]:
    with open(a, newline="", encoding="utf-8") as f:
        ra = list(csv.DictReader(f))
    with open(b, newline="", encoding="utf-8") as f:
        rb = list(csv.DictReader(f))
    out: dict[str, Any] = {
        "file": a.name,
        "rows": [len(ra), len(rb)],
        "differences": {},
    }
    if len(ra) != len(rb):
        out["error"] = f"row counts differ: {len(ra)} vs {len(rb)}"
        return out
    cols_a = list(ra[0]) if ra else []
    cols_b = list(rb[0]) if rb else []
    missing = sorted(set(cols_a) ^ set(cols_b))
    if missing:
        out["column_mismatch"] = missing
    compared = [c for c in cols_a if c in set(cols_b) and not _skip(c, include_wall)]
    out["columns_compared"] = len(compared)
    for col in compared:
        worst, mismatches = 0.0, 0
        for x, y in zip(ra, rb, strict=True):
            xs, ys = x[col], y[col]
            if xs == ys:
                continue
            fx, fy = _as_float(xs), _as_float(ys)
            if fx is None or fy is None:
                mismatches += 1
                continue
            if math.isnan(fx) and math.isnan(fy):
                continue
            d = abs(fx - fy)
            if not (d <= atol + rtol * abs(fx)):
                mismatches += 1
                worst = max(worst, d if math.isfinite(d) else math.inf)
        if mismatches:
            out["differences"][col] = {
                "mismatched_rows": mismatches,
                "max_abs_diff": worst,
            }
    return out


def diff_dirs(
    a: Path, b: Path, rtol: float = 0.0, atol: float = 0.0, include_wall: bool = False
) -> dict[str, Any]:
    files_a = {p.name for p in a.glob("*.csv")}
    files_b = {p.name for p in b.glob("*.csv")}
    if not files_a:
        raise ValueError(f"No CSV files in {a}")
    report = {
        "a": str(a),
        "b": str(b),
        "rtol": rtol,
        "atol": atol,
        "only_in_a": sorted(files_a - files_b),
        "only_in_b": sorted(files_b - files_a),
        "files": [
            diff_csv(a / n, b / n, rtol, atol, include_wall)
            for n in sorted(files_a & files_b)
        ],
    }
    report["identical"] = not report["only_in_a"] and all(
        not f["differences"] and "error" not in f and "column_mismatch" not in f
        for f in report["files"]
    )
    return report


def print_diff(report: dict[str, Any]) -> None:
    tol = f"rtol={report['rtol']:g}, atol={report['atol']:g}"
    print(
        f"diff {report['a']}\n  vs {report['b']}  ({tol}; wall-clock columns skipped)"
    )
    for f in report["files"]:
        status = (
            "error" if "error" in f else ("differs" if f["differences"] else "match")
        )
        print(f"  {f['file']:<26} rows {f['rows'][0]:>5}  {status}")
        if "error" in f:
            print(f"    {f['error']}")
        if f.get("column_mismatch"):
            print(f"    columns in one file only: {f['column_mismatch']}")
        for col, d in f["differences"].items():
            print(
                f"    {col}: {d['mismatched_rows']} rows, max abs diff {d['max_abs_diff']:.3e}"
            )
    for name in report["only_in_a"]:
        print(f"  {name}: missing in second directory")
    print("IDENTICAL within tolerance" if report["identical"] else "DIFFERENT")


# --------------------------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------------------------


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "experiment_dir", type=Path, help="result directory with manifest.json"
    )
    p.add_argument(
        "--output-root",
        type=Path,
        default=Path("systolic-drift-results") / "reproduced",
        help="where the re-run writes its experiment directory",
    )
    p.add_argument("--dry-run", action="store_true", help="print the command and exit")
    p.add_argument(
        "--diff", action="store_true", help="diff the re-run with the original"
    )
    p.add_argument("--rtol", type=float, default=0.0)
    p.add_argument("--atol", type=float, default=0.0)
    p.add_argument(
        "overrides", nargs="*", help="after --: arguments appended to the command"
    )


def run(
    args: argparse.Namespace, argv: Sequence[str] | None
) -> tuple[int, Path | None]:
    from systolic_drift.cli import COMMANDS

    manifest_path = args.experiment_dir / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        command, new_argv = reproduction_argv(
            manifest, args.output_root, args.overrides
        )
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2, None
    if command not in COMMANDS or not COMMANDS[command].reproducible:
        print(
            f"error: recorded subcommand '{command}' is not reproducible",
            file=sys.stderr,
        )
        return 2, None
    print("reproducing: " + shlex.join(["systolic-drift", command, *new_argv]))
    if args.dry_run:
        return 0, None
    cmd = COMMANDS[command]
    parser = argparse.ArgumentParser(prog=f"systolic-drift {command}")
    cmd.add_arguments(parser)  # the output root is always passed explicitly
    code, out_dir = cmd.run(parser.parse_args(new_argv), new_argv)
    if code != 0 or out_dir is None or not args.diff:
        return code, out_dir
    report = diff_dirs(args.experiment_dir, out_dir, args.rtol, args.atol)
    print_diff(report)
    return (0 if report["identical"] else 1), out_dir


def add_diff_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("a", type=Path)
    p.add_argument("b", type=Path)
    p.add_argument("--rtol", type=float, default=0.0)
    p.add_argument("--atol", type=float, default=0.0)
    p.add_argument(
        "--include-wall", action="store_true", help="also compare wall-clock columns"
    )
    p.add_argument("--json", action="store_true")


def run_diff(
    args: argparse.Namespace, argv: Sequence[str] | None
) -> tuple[int, Path | None]:
    try:
        report = diff_dirs(args.a, args.b, args.rtol, args.atol, args.include_wall)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2, None
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print_diff(report)
    return (0 if report["identical"] else 1), None
