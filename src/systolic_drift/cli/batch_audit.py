"""``systolic-drift batch-audit``: batch invariance and execution-path experiment (v0.3).

Examples (FP32)::

    systolic-drift batch-audit
    systolic-drift batch-audit --device mps --batch-sizes 1,2,4,8

Inference only, teacher-forced. Each request is compared with itself executed alone, after a
run-to-run determinism gate. Dimensions, controls and terminology: docs/methods/batch-invariance.md.
"""

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from systolic_drift.cli._common import (
    DEFAULT_RESULTS_DIR,
    add_model_args,
    add_run_args,
    announce_outputs,
    int_list,
    invocation,
    packaged_prompts,
    str_list,
    torch_determinism,
)
from systolic_drift.errors import user_input

NAME = "batch-audit"
SUMMARY = "compare each request alone vs in other batch/padding/prefill contexts (v0.3)"


def add_arguments(p: argparse.ArgumentParser, output_root: Path) -> None:
    from systolic_drift.batch_invariance import BatchInvarianceSpec

    d = BatchInvarianceSpec()
    add_model_args(p)
    p.add_argument(
        "--threads", type=int, default=None, help="torch.set_num_threads (CPU)"
    )
    p.add_argument("--prompts", type=Path, default=packaged_prompts("batch_v0_3.jsonl"))
    p.add_argument("--max-seq-len", type=int, default=32)
    p.add_argument("--batch-sizes", type=int_list, default=d.batch_sizes)
    p.add_argument("--order-batch-size", type=int, default=d.order_batch_size)
    p.add_argument("--pad-extra", type=int_list, default=d.pad_extra)
    p.add_argument("--padding-sides", type=str_list, default=d.padding_sides)
    p.add_argument(
        "--composition-batch-size", type=int, default=d.composition_batch_size
    )
    p.add_argument("--composition-sets", type=int, default=d.composition_sets)
    p.add_argument("--prefill-chunks", type=int_list, default=d.prefill_chunks)
    p.add_argument(
        "--equal-len", type=int, default=None, help="default: shortest prompt"
    )
    p.add_argument("--repeats", type=int, default=d.repeats)
    p.add_argument("--top-k", type=int, default=d.top_k)
    p.add_argument("--no-attribution", action="store_true")
    p.add_argument("--max-attributions", type=int, default=d.max_attributions)
    p.add_argument("--max-batch-tokens", type=int, default=d.max_batch_tokens)
    p.add_argument("--pad-token-id", type=int, default=None)
    add_run_args(p, output_root)


def _pad_token_id(tokenizer: object, override: int | None) -> int:
    if override is not None:
        return override
    for attr in ("pad_token_id", "eos_token_id"):
        value = getattr(tokenizer, attr, None)
        if isinstance(value, int):
            return value
    return 0


def run(
    args: argparse.Namespace, argv: Sequence[str] | None
) -> tuple[int, Path | None]:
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
        load_hf_model,
        resolve_model_revision,
        tokenizer_metadata,
    )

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
        notes=invocation(NAME, argv),
    )
    with user_input():
        spec.validate()  # fail before loading the model
    if args.threads is not None:
        if args.threads < 1:
            print("--threads must be >= 1", file=sys.stderr)
            return 2, None
        torch.set_num_threads(args.threads)

    deterministic = not args.no_deterministic_algorithms
    with torch_determinism(args.seed, deterministic):
        with user_input():
            prompts = load_prompts_jsonl(args.prompts)
        model, tokenizer = load_hf_model(
            args.model_id, args.revision, args.dtype, args.device
        )
        with user_input():
            tokenized = tokenize_prompts(
                tokenizer, prompts, args.max_seq_len, args.store_prompt_text
            )
            _, _, t_eq = build_requests(tokenized, spec.equal_len)
        pad_id = _pad_token_id(tokenizer, args.pad_token_id)
        print(
            f"{len(tokenized)} prompts, tokens {[len(p.input_ids) for p in tokenized]}, "
            f"equal_len {t_eq}, pad id {pad_id}, device {args.device}, "
            f"{torch.get_num_threads()} threads"
        )
        t0 = time.perf_counter()
        results = run_batch_invariance(model, tokenized, spec, pad_id)
        elapsed = time.perf_counter() - t0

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
        tokenizer_info=tokenizer_metadata(tokenizer),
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
    announce_outputs(out_dir, args.html)
    return 0, out_dir


def main(
    argv: Sequence[str] | None = None,
    output_root: Path = DEFAULT_RESULTS_DIR / "batch_invariance",
    prog: str | None = None,
) -> int:
    p = argparse.ArgumentParser(
        prog=prog, description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    add_arguments(p, output_root)
    args = p.parse_args(argv)
    return run(args, argv)[0]
