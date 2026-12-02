"""``systolic-drift`` command-line interface (v1.1).

Each command is a thin layer over the Python API: it parses arguments, calls the experiment
runner and writes a self-contained result directory. The same modules back the historical
``scripts/run_*.py`` entry points, which keep their arguments and repository-relative defaults.
"""

import argparse
import os
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

from systolic_drift.cli import (
    ablation,
    audit,
    batch_audit,
    configs,
    demo,
    impact,
    mitigate,
    report,
    reproduce,
    simulate,
    study,
)
from systolic_drift.cli._common import DEFAULT_RESULTS_DIR
from systolic_drift.errors import ModelLoadError, UsageError

DEBUG_ENV = "SYSTOLIC_DRIFT_DEBUG"
DEBUG_HELP = f"show the full traceback of expected errors (or set {DEBUG_ENV}=1)"

RunFn = Callable[[argparse.Namespace, Sequence[str] | None], tuple[int, Path | None]]


@dataclass(frozen=True)
class Command:
    summary: str
    doc: str | None
    add_arguments: Callable[[argparse.ArgumentParser], None]
    run: RunFn
    reproducible: bool = False
    # Name of a nargs="*" positional that receives every token after the first "--".
    passthrough: str | None = None


def _with_root(
    module: ModuleType, root: Path
) -> Callable[[argparse.ArgumentParser], None]:
    return lambda p: module.add_arguments(p, root)


def _experiment(module: ModuleType, subdir: str) -> Command:
    return Command(
        module.SUMMARY,
        module.__doc__,
        _with_root(module, DEFAULT_RESULTS_DIR / subdir),
        module.run,
        reproducible=True,
    )


COMMANDS: dict[str, Command] = {
    demo.NAME: _experiment(demo, "demo"),
    simulate.NAME: Command(
        simulate.SUMMARY, simulate.__doc__, simulate.add_arguments, simulate.run
    ),
    audit.NAME: _experiment(audit, "conformance"),
    impact.NAME: _experiment(impact, "model_impact"),
    batch_audit.NAME: _experiment(batch_audit, "batch_invariance"),
    mitigate.NAME: _experiment(mitigate, "mitigation"),
    study.NAME: _experiment(study, "arithmetic_study"),
    ablation.NAME: Command(
        ablation.SUMMARY,
        ablation.__doc__,
        _with_root(ablation, DEFAULT_RESULTS_DIR / "ablation"),
        ablation.run,
    ),
    configs.NAME: Command(
        configs.SUMMARY, configs.__doc__, configs.add_arguments, configs.run
    ),
    report.NAME: Command(
        report.SUMMARY, report.__doc__, report.add_arguments, report.run
    ),
    reproduce.NAME: Command(
        reproduce.SUMMARY,
        reproduce.__doc__,
        reproduce.add_arguments,
        reproduce.run,
        passthrough="overrides",
    ),
    reproduce.DIFF_NAME: Command(
        reproduce.DIFF_SUMMARY,
        reproduce.__doc__,
        reproduce.add_diff_arguments,
        reproduce.run_diff,
    ),
}


def _version() -> str:
    from systolic_drift.experiment import package_version

    return package_version()


def _top_parser() -> argparse.ArgumentParser:
    lines = [f"  {name:<12} {c.summary}" for name, c in COMMANDS.items()]
    p = argparse.ArgumentParser(
        prog="systolic-drift",
        description="Numerical reliability and diagnostics for LLM execution.",
        epilog="commands:\n"
        + "\n".join(lines)
        + "\n\nRun `systolic-drift <command> --help` for the options of a command.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--version", action="version", version=f"systolic-drift {_version()}"
    )
    p.add_argument("--debug", action="store_true", help=DEBUG_HELP)
    p.add_argument("command", choices=tuple(COMMANDS), metavar="command")
    return p


def _expected_errors() -> tuple[type[Exception], ...]:
    # UnsupportedModelError lives in the torch runtime; it can only have been raised if that
    # module is already imported, so do not import torch just to name it.
    runtime = sys.modules.get("systolic_drift.runtime")
    extra = (runtime.UnsupportedModelError,) if runtime else ()
    return (UsageError, ModelLoadError, *extra)


def _split_debug(args: list[str]) -> tuple[bool, list[str]]:
    """Remove ``--debug`` (before any ``--``), so that it is not recorded in manifests."""
    cut = args.index("--") if "--" in args else len(args)
    head = [a for a in args[:cut] if a != "--debug"]
    debug = len(head) != cut or os.environ.get(DEBUG_ENV, "") not in ("", "0")
    return debug, head + args[cut:]


def main(argv: Sequence[str] | None = None) -> int:
    debug, args = _split_debug(list(sys.argv[1:] if argv is None else argv))
    if not args or args[0] not in COMMANDS:
        _top_parser().parse_args(args or ["--help"])
        return 2  # unreachable: argparse exits on --help / invalid choice
    name, rest = args[0], args[1:]
    cmd = COMMANDS[name]
    p = argparse.ArgumentParser(
        prog=f"systolic-drift {name}",
        description=cmd.doc,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    cmd.add_arguments(p)
    p.add_argument("--debug", action="store_true", help=DEBUG_HELP)
    # Commands with a pass-through positional take everything after the first "--" verbatim.
    # Split here instead of relying on argparse: before Python 3.12 a "--" followed by
    # option-like tokens is not consumed by a trailing nargs="*" positional ("unrecognized
    # arguments: -- --top-k 3" on 3.10 and 3.11).
    passthrough = cmd.passthrough
    if passthrough and "--" in rest:
        cut = rest.index("--")
        parsed = p.parse_args(rest[:cut])
        setattr(parsed, passthrough, [*getattr(parsed, passthrough), *rest[cut + 1 :]])
    else:
        parsed = p.parse_args(rest)
    try:
        return cmd.run(parsed, rest)[0]
    except Exception as exc:
        if debug or not isinstance(exc, _expected_errors()):
            raise
        print(f"error: {' '.join(str(exc).split())}", file=sys.stderr)
        return 2
