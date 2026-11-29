"""Run the v0.3 batch-invariance / execution-path experiment and write a result directory.

Example (CPU, FP32, defaults)::

    uv run python scripts/run_batch_invariance.py
    uv run python scripts/run_batch_invariance.py --device mps

Inference only, teacher-forced. Each request is compared with itself executed alone; see
docs/BATCH_INVARIANCE.md for the dimensions, controls and terminology.
"""

import argparse
import shlex
import sys
import time
from pathlib import Path

import torch

from systolic_drift.batch_invariance import (
    BatchInvarianceSpec,
    build_batch_manifest,
    build_requests,
    run_batch_invariance,
)
from systolic_drift.batch_reporting import write_artifacts
from systolic_drift.experiment import (
    experiment_id,
    load_prompts_jsonl,
    tokenize_prompts,
)
from systolic_drift.runtime import (
    SUPPORTED_DEVICES,
    SUPPORTED_MODEL_DTYPES,
    load_hf_model,
    resolve_model_revision,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _int_list(text: str) -> tuple[int, ...]:
    try:
        return tuple(int(x) for x in text.split(",") if x.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"expected comma-separated integers, got '{text}'"
        ) from exc


def _str_list(text: str) -> tuple[str, ...]:
    return tuple(x.strip() for x in text.split(",") if x.strip())


def parse_args() -> argparse.Namespace:
    d = BatchInvarianceSpec()
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    p.add_argument("--model-id", default="HuggingFaceTB/SmolLM2-135M")
    p.add_argument(
        "--revision", default=None, help="Hub revision (branch, tag or commit)"
    )
    p.add_argument("--device", choices=SUPPORTED_DEVICES, default="cpu")
    p.add_argument("--dtype", choices=tuple(SUPPORTED_MODEL_DTYPES), default="float32")
    p.add_argument(
        "--threads", type=int, default=None, help="torch.set_num_threads (CPU)"
    )
    p.add_argument(
        "--prompts", type=Path, default=REPO_ROOT / "prompts" / "batch_v0_3.jsonl"
    )
    p.add_argument("--max-seq-len", type=int, default=32)
    p.add_argument("--batch-sizes", type=_int_list, default=d.batch_sizes)
    p.add_argument("--order-batch-size", type=int, default=d.order_batch_size)
    p.add_argument("--pad-extra", type=_int_list, default=d.pad_extra)
    p.add_argument("--padding-sides", type=_str_list, default=d.padding_sides)
    p.add_argument(
        "--composition-batch-size", type=int, default=d.composition_batch_size
    )
    p.add_argument("--composition-sets", type=int, default=d.composition_sets)
    p.add_argument("--prefill-chunks", type=_int_list, default=d.prefill_chunks)
    p.add_argument(
        "--equal-len", type=int, default=None, help="default: shortest prompt"
    )
    p.add_argument("--repeats", type=int, default=d.repeats)
    p.add_argument("--top-k", type=int, default=d.top_k)
    p.add_argument("--no-attribution", action="store_true")
    p.add_argument("--max-attributions", type=int, default=d.max_attributions)
    p.add_argument("--max-batch-tokens", type=int, default=d.max_batch_tokens)
    p.add_argument("--pad-token-id", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-deterministic-algorithms", action="store_true")
    p.add_argument(
        "--store-prompt-text",
        action="store_true",
        help="write raw prompt text into manifest.json (off by default; ids and hashes only)",
    )
    p.add_argument("--no-figures", action="store_true")
    p.add_argument(
        "--output-root", type=Path, default=REPO_ROOT / "results" / "batch_invariance"
    )
    return p.parse_args()


def _pad_token_id(tokenizer: object, override: int | None) -> int:
    if override is not None:
        return override
    for attr in ("pad_token_id", "eos_token_id"):
        value = getattr(tokenizer, attr, None)
        if isinstance(value, int):
            return value
    return 0


def main() -> int:
    args = parse_args()
    spec = BatchInvarianceSpec(
        batch_sizes=args.batch_sizes,
        order_batch_size=args.order_batch_size,
        pad_extra=args.pad_extra,
        padding_sides=args.padding_sides,
        composition_batch_size=args.composition_batch_size,
        composition_sets=args.composition_sets,
        prefill_chunks=args.prefill_chunks,
        equal_len=args.equal_len,
        repeats=args.repeats,
        top_k=args.top_k,
        attribute=not args.no_attribution,
        max_attributions=args.max_attributions,
        max_batch_tokens=args.max_batch_tokens,
        pad_token_id=args.pad_token_id,
        notes={"command": shlex.join(["python", *sys.argv])},
    )
    spec.validate()  # fail before loading the model
    if args.threads is not None:
        if args.threads < 1:
            print("--threads must be >= 1", file=sys.stderr)
            return 2
        torch.set_num_threads(args.threads)

    torch.manual_seed(args.seed)
    deterministic = not args.no_deterministic_algorithms
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(deterministic)
    try:
        prompts = load_prompts_jsonl(args.prompts)
        model, tokenizer = load_hf_model(
            args.model_id, args.revision, args.dtype, args.device
        )
        tokenized = tokenize_prompts(
            tokenizer, prompts, args.max_seq_len, args.store_prompt_text
        )
        pad_id = _pad_token_id(tokenizer, args.pad_token_id)
        _, _, t_eq = build_requests(tokenized, spec.equal_len)
        print(
            f"{len(tokenized)} prompts, tokens {[len(p.input_ids) for p in tokenized]}, "
            f"equal_len {t_eq}, pad id {pad_id}, device {args.device}, "
            f"{torch.get_num_threads()} threads"
        )
        t0 = time.perf_counter()
        results = run_batch_invariance(model, tokenized, spec, pad_id)
        elapsed = time.perf_counter() - t0
    finally:
        torch.use_deterministic_algorithms(previous)

    manifest = build_batch_manifest(
        model=model,
        model_id=args.model_id,
        requested_revision=args.revision,
        resolved_revision=resolve_model_revision(args.model_id, args.revision),
        model_dtype=args.dtype,
        device=args.device,
        prompts=tokenized,
        max_seq_len=args.max_seq_len,
        spec=spec,
        pad_token_id=pad_id,
        equal_len=t_eq,
        seed=args.seed,
        deterministic_algorithms=deterministic,
        tokenizer_info={
            "class": type(tokenizer).__name__,
            "add_special_tokens": True,
            "bos_token_id": getattr(tokenizer, "bos_token_id", None),
            "pad_token_id": getattr(tokenizer, "pad_token_id", None),
            "eos_token_id": getattr(tokenizer, "eos_token_id", None),
        },
    )
    manifest["measured_experiment_wall_time_s"] = round(elapsed, 3)
    out_dir = write_artifacts(
        results,
        manifest,
        args.output_root,
        experiment_id(manifest),
        not args.no_figures,
    )
    comps = results["comparisons"]
    equal = sum(c["bitwise_equal"] for c in comps)
    print(
        f"{len(results['context_runs'])} contexts, {equal}/{len(comps)} comparisons bitwise "
        f"equal, {results['attribution_status']['attributed']} attributed, {elapsed:.1f}s"
    )
    print(f"Results: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
