"""``systolic-drift configs``: list the named arithmetic configurations and supported options."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from systolic_drift.errors import UsageError

NAME = "configs"
SUMMARY = "list configuration sets, emulation labels, devices, dtypes and projections"


def describe() -> dict[str, Any]:
    from systolic_drift.config_sets import CONFIG_SETS
    from systolic_drift.emulator import config_summary
    from systolic_drift.mitigation import FAMILIES_BY_NAME
    from systolic_drift.runtime import (
        PROJECTION_PATHS,
        SUPPORTED_DEVICES,
        SUPPORTED_MODEL_DTYPES,
        SUPPORTED_MODEL_TYPES,
    )

    return {
        "config_sets": {
            name: [
                {
                    "label": c.label,
                    **config_summary(c.config),
                    "description": c.description,
                }
                for c in configs
            ]
            for name, configs in CONFIG_SETS.items()
        },
        "mitigation_families": {
            name: f.description for name, f in FAMILIES_BY_NAME.items()
        },
        "supported": {
            "model_types": list(SUPPORTED_MODEL_TYPES),
            "devices": list(SUPPORTED_DEVICES),
            "model_dtypes": list(SUPPORTED_MODEL_DTYPES),
            "projections": list(PROJECTION_PATHS),
        },
    }


def run(
    args: argparse.Namespace, argv: Sequence[str] | None
) -> tuple[int, Path | None]:
    d = describe()
    if args.set and args.set not in d["config_sets"]:
        raise UsageError(
            f"unknown config set '{args.set}'; known: {', '.join(d['config_sets'])}"
        )
    if args.json:
        print(json.dumps(d, indent=2))
        return 0, None
    for name, configs in d["config_sets"].items():
        if args.set and name != args.set:
            continue
        print(f"[{name}]")
        for c in configs:
            print(
                f"  {c['label']:<28} operands {c['operands']}; accumulator {c['accumulator']}; "
                f"{c['reduction']}"
            )
    if not args.set:
        print("[mitigation families]")
        for name, desc in d["mitigation_families"].items():
            print(f"  {name:<28} {desc}")
        s = d["supported"]
        print(
            f"[supported] model types {s['model_types']}, devices {s['devices']}, "
            f"model dtypes {s['model_dtypes']}, projections {s['projections']}"
        )
    return 0, None


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--set", default=None, help="show one configuration set only")
    p.add_argument("--json", action="store_true")


def main(argv: Sequence[str] | None = None, prog: str | None = None) -> int:
    p = argparse.ArgumentParser(prog=prog, description=__doc__)
    add_arguments(p)
    return run(p.parse_args(argv), argv)[0]
