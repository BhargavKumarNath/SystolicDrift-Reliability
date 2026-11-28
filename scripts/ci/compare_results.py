"""Compare a candidate results CSV against a committed reference CSV with explicit tolerances.

Used by CI numerical-regression jobs. Rows are matched on ``--key`` columns. Every candidate row
must exist in the reference (sharded runs may cover a subset); with ``--require-all`` every
reference row must also be present. A metric passes when
``|candidate - reference| <= atol + rtol * |reference|`` (``numpy.isclose`` semantics).

    python scripts/ci/compare_results.py \
        --reference results/ablation_summary.csv --candidate /tmp/run/ablation_summary.csv \
        --key layer,input_dtype,array_size,dataflow,loop_order,acc_dtype \
        --metric rel_l2_error=1e-3 --metric total_cycles=0 --require-all

``--metric COLUMN=RTOL[:ATOL]``; ``--where COLUMN=V1|V2`` restricts the comparison to rows whose
column takes one of the listed values (repeatable, combined with AND).
"""

import argparse
import csv
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class MetricSpec:
    column: str
    rtol: float
    atol: float


def parse_metric(text: str) -> MetricSpec:
    try:
        column, tol = text.split("=", 1)
        rtol_s, _, atol_s = tol.partition(":")
        spec = MetricSpec(
            column.strip(), float(rtol_s), float(atol_s) if atol_s else 0.0
        )
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"expected COLUMN=RTOL[:ATOL], got '{text}'"
        ) from exc
    if spec.rtol < 0 or spec.atol < 0:
        raise argparse.ArgumentTypeError(f"tolerances must be >= 0 in '{text}'")
    return spec


def parse_where(text: str) -> tuple[str, frozenset[str]]:
    column, sep, values = text.partition("=")
    if not sep or not column:
        raise argparse.ArgumentTypeError(f"expected COLUMN=V1|V2, got '{text}'")
    return column, frozenset(values.split("|"))


def load_rows(
    path: Path, key: list[str], where: list[tuple[str, frozenset[str]]]
) -> dict[tuple[str, ...], dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = [
            c for c in key + [w[0] for w in where] if c not in (reader.fieldnames or [])
        ]
        if missing:
            raise SystemExit(f"{path}: missing columns {missing}")
        rows: dict[tuple[str, ...], dict[str, str]] = {}
        for row in reader:
            if all(row[c] in vals for c, vals in where):
                k = tuple(row[c] for c in key)
                if k in rows:
                    raise SystemExit(f"{path}: duplicate key {k}")
                rows[k] = row
    return rows


def compare(
    reference: dict[tuple[str, ...], dict[str, str]],
    candidate: dict[tuple[str, ...], dict[str, str]],
    metrics: list[MetricSpec],
    require_all: bool,
) -> tuple[list[str], list[str]]:
    """Return (failure messages, per-metric summary lines)."""
    failures: list[str] = []
    if not candidate:
        failures.append("candidate has no rows after filtering")
    extra = sorted(set(candidate) - set(reference))
    if extra:
        failures.append(
            f"{len(extra)} candidate rows not in reference, e.g. {extra[0]}"
        )
    if require_all:
        absent = sorted(set(reference) - set(candidate))
        if absent:
            failures.append(
                f"{len(absent)} reference rows missing from candidate, e.g. {absent[0]}"
            )

    summary: list[str] = []
    shared = sorted(set(candidate) & set(reference))
    for spec in metrics:
        worst, worst_key, bad = 0.0, None, 0
        for k in shared:
            r_raw, c_raw = reference[k].get(spec.column), candidate[k].get(spec.column)
            if r_raw is None or c_raw is None:
                failures.append(f"column '{spec.column}' missing")
                break
            try:
                r, c = float(r_raw), float(c_raw)
            except ValueError:
                if r_raw != c_raw:
                    bad += 1
                    failures.append(f"{spec.column} {k}: '{c_raw}' != '{r_raw}'")
                continue
            if math.isnan(r) or math.isnan(c):
                ok = math.isnan(r) and math.isnan(c)
                rel = 0.0 if ok else math.inf
            else:
                ok = abs(c - r) <= spec.atol + spec.rtol * abs(r)
                rel = abs(c - r) / abs(r) if r != 0 else (0.0 if c == 0 else math.inf)
            if rel > worst or worst_key is None:
                worst, worst_key = rel, k
            if not ok:
                bad += 1
                failures.append(
                    f"{spec.column} {k}: candidate {c:.6g} vs reference {r:.6g} "
                    f"(rel {rel:.3g} > rtol {spec.rtol:g}, atol {spec.atol:g})"
                )
        summary.append(
            f"| `{spec.column}` | {spec.rtol:g} | {spec.atol:g} | {worst:.3g} | "
            f"{bad}/{len(shared)} | {worst_key} |"
        )
    return failures, summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--key", required=True, help="comma-separated key columns")
    p.add_argument("--metric", type=parse_metric, action="append", required=True)
    p.add_argument("--where", type=parse_where, action="append", default=[])
    p.add_argument("--require-all", action="store_true")
    p.add_argument("--title", default="Numerical regression")
    args = p.parse_args(argv)

    key = [k.strip() for k in args.key.split(",") if k.strip()]
    reference = load_rows(args.reference, key, args.where)
    candidate = load_rows(args.candidate, key, args.where)
    failures, summary = compare(reference, candidate, args.metric, args.require_all)

    report = [
        f"### {args.title}: {'PASS' if not failures else 'FAIL'}",
        "",
        f"{len(candidate)} candidate rows vs {len(reference)} reference rows"
        + (f" (filter: {args.where})" if args.where else ""),
        "",
        "| metric | rtol | atol | worst rel diff | failing rows | worst row |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
        *summary,
    ]
    if failures:
        report += ["", "Failures (first 20):", *[f"- {m}" for m in failures[:20]]]
    text = "\n".join(report) + "\n"
    print(text)
    step_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if step_summary:
        with open(step_summary, "a", encoding="utf-8") as f:
            f.write(text + "\n")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
