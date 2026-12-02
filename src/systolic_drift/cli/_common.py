"""Argument types and shared options for the ``systolic-drift`` commands."""

import argparse
import shlex
import sys
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from importlib import resources
from pathlib import Path
from typing import Any

DEFAULT_MODEL_ID = "HuggingFaceTB/SmolLM2-135M"
DEFAULT_RESULTS_DIR = Path("systolic-drift-results")
PACKAGED_PROMPT_SETS = ("smoke_v0_2.jsonl", "batch_v0_3.jsonl")


def packaged_prompts(name: str) -> Path:
    """Path of a prompt set shipped with the package (``data/prompts/<name>``)."""
    if name not in PACKAGED_PROMPT_SETS:
        raise ValueError(
            f"Unknown packaged prompt set '{name}'; known: {PACKAGED_PROMPT_SETS}"
        )
    return Path(
        str(resources.files("systolic_drift").joinpath("data", "prompts", name))
    )


def int_list(text: str) -> tuple[int, ...]:
    try:
        return tuple(int(x) for x in text.split(",") if x.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"expected comma-separated integers, got '{text}'"
        ) from exc


def str_list(text: str) -> tuple[str, ...]:
    return tuple(x.strip() for x in text.split(",") if x.strip())


def add_model_args(p: argparse.ArgumentParser) -> None:
    from systolic_drift.runtime import SUPPORTED_DEVICES, SUPPORTED_MODEL_DTYPES

    p.add_argument(
        "--model-id",
        "--model",
        default=DEFAULT_MODEL_ID,
        help="Hugging Face model id or local checkpoint directory (Llama family only)",
    )
    p.add_argument(
        "--revision", default=None, help="Hub revision (branch, tag or commit)"
    )
    p.add_argument("--device", choices=SUPPORTED_DEVICES, default="cpu")
    p.add_argument("--dtype", choices=tuple(SUPPORTED_MODEL_DTYPES), default="float32")


def add_run_args(p: argparse.ArgumentParser, output_root: Path) -> None:
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--no-deterministic-algorithms",
        action="store_true",
        help="do not call torch.use_deterministic_algorithms(True)",
    )
    p.add_argument(
        "--store-prompt-text",
        action="store_true",
        help="write raw prompt text into manifest.json (off by default; ids and hashes only)",
    )
    p.add_argument("--no-figures", action="store_true")
    p.add_argument("--output-root", type=Path, default=output_root)
    add_html_arg(p)


def add_html_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--html",
        action="store_true",
        help="also write report.html: one self-contained file (figures embedded, no network)",
    )


def announce_outputs(out_dir: Path, html: bool) -> Path | None:
    """Print where the results and reports are; with ``html`` also render ``report.html``."""
    print(f"Results: {out_dir}")
    report = out_dir / "report.md"
    if report.exists():
        print(f"Report: {report}")
    if not html:
        print(f"HTML report: run `systolic-drift report {out_dir}` (or pass --html)")
        return None
    from systolic_drift.html_report import write_html_report

    path = write_html_report(out_dir)
    print(f"HTML report: {path}")
    return path


def invocation(command: str, argv: Sequence[str] | None) -> dict[str, Any]:
    """Recorded in ``spec.notes`` so that ``systolic-drift reproduce`` can re-run the command.

    ``command`` keeps the historical ``python <script> ...`` form when invoked through a script
    shim; ``invocation`` records the subcommand and its arguments.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    prog = Path(sys.argv[0]).name if sys.argv and sys.argv[0] else "systolic-drift"
    if prog.endswith(".py"):
        shown = shlex.join(["python", sys.argv[0], *args])
    else:
        shown = shlex.join(["systolic-drift", command, *args])
    return {"command": shown, "invocation": {"subcommand": command, "argv": args}}


@contextmanager
def torch_determinism(seed: int, deterministic: bool) -> Generator[None]:
    """Seed torch and set deterministic algorithms for the block, restoring the old flag."""
    import torch

    torch.manual_seed(seed)
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(deterministic)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(previous)


def tokenizer_info(tokenizer: Any) -> dict[str, Any]:
    """Tokenizer fields as recorded by the v0.2 to v0.5 runners (manifest compatibility)."""
    return {
        "class": type(tokenizer).__name__,
        "add_special_tokens": True,
        "bos_token_id": getattr(tokenizer, "bos_token_id", None),
    }
