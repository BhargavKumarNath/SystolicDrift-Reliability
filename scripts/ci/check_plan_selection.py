"""Check that a v0.5 mitigation result's ranked plans follow from its own sensitivity profile.

Selective and reverse-control plans upgrade the k most or least sensitive projection units, ranked
by single-unit mean KL (``systolic_drift.mitigation.rank_units``). Near-tied units can swap rank
under FP32-level platform differences, so the overridden-unit set of a ranked plan is not
portable across machines. This gate checks instead that, within one run:

1. the ``rank`` column of sensitivity.csv equals ``rank_units`` recomputed from its ``kl_mean``;
2. every ranked plan's ``overridden_units_digest`` equals the digest of the top (selective) or
   bottom (reverse control) ``k`` units of that ranking for the plan's base configuration.

Usage: ``python scripts/ci/check_plan_selection.py <result_dir>``; exits 1 on any mismatch.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

from systolic_drift.mitigation import rank_units

RANKED_KINDS = {"selective": "most", "reverse_control": "least"}


def _digest(units: list[str]) -> str:
    # Same definition as systolic_drift.mitigation._units_digest.
    return hashlib.sha256(json.dumps(sorted(units)).encode()).hexdigest()[:16]


def _read(path: Path) -> list[dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _rankings(rows: list[dict[str, str]]) -> tuple[dict, list[str]]:
    """Per (family, base_config): unit labels most sensitive first, plus rank-column failures."""
    groups: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        groups.setdefault((r["family"], r["base_config"]), []).append(
            {
                "unit": r["unit"],
                "kl_mean": float(r["kl_mean"]) if r["kl_mean"] != "" else float("nan"),
                "layer_idx": int(r["layer_idx"]),
                "projection_order": int(r["projection_order"]),
                "recorded_rank": int(r["rank"]),
            }
        )
    out, failures = {}, []
    for key, profile in groups.items():
        ranked = rank_units(profile)
        for r in ranked:
            if r["rank"] != r["recorded_rank"]:
                failures.append(
                    f"sensitivity {key} {r['unit']}: recorded rank {r['recorded_rank']} "
                    f"!= recomputed {r['rank']}"
                )
        out[key] = [r["unit"] for r in ranked]
    return out, failures


def check(result_dir: Path) -> tuple[int, list[str]]:
    """Return (number of ranked plan rows checked, failure messages)."""
    rankings, failures = _rankings(_read(result_dir / "sensitivity.csv"))
    checked = 0
    for p in _read(result_dir / "plans.csv"):
        side = RANKED_KINDS.get(p["kind"])
        if side is None:
            continue
        checked += 1
        order = rankings.get((p["family"], p["base_config"]))
        if order is None:
            failures.append(
                f"{p['plan_id']} [{p['prompt_set']}]: no sensitivity profile"
            )
            continue
        k = int(p["k"])
        units = order[:k] if side == "most" else order[::-1][:k]
        expected = _digest(units)
        if p["overridden_units_digest"] != expected or int(p["units_overridden"]) != k:
            failures.append(
                f"{p['plan_id']} [{p['prompt_set']}]: digest {p['overridden_units_digest']} "
                f"(units_overridden {p['units_overridden']}) != {expected} from the "
                f"{side} {k} units of the run's own ranking"
            )
    return checked, failures


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Check v0.5 ranked plans against the run's own sensitivity ranking."
    )
    ap.add_argument("result_dir", type=Path)
    args = ap.parse_args(argv)
    checked, failures = check(args.result_dir)
    status = "PASS" if not failures and checked else "FAIL"
    print(f"### v0.5 ranked-plan selection consistency: {status}\n")
    print(
        f"{checked} ranked plan rows checked against the run's own sensitivity ranking"
    )
    for f in failures[:20]:
        print(f"- {f}")
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
