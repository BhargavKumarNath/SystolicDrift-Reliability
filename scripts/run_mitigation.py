"""Run the v0.5 mitigation and cost/accuracy optimisation experiment and write a result directory.

Default (CPU, FP32 reference, every decoder projection of SmolLM2-135M in scope, all three
strategy families, calibration on the v0.2 smoke prompts, held-out validation on the v0.3
prompts that do not appear in the calibration set)::

    uv run python scripts/run_mitigation.py --revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2

One family (as the CI shards do), or a partial scope for a quick look::

    uv run python scripts/run_mitigation.py --families weight-format
    uv run python scripts/run_mitigation.py --families bf16-accumulation --layers 0,29

Inference only. Every projection in the scope is replaced at once in each plan. Costs are
analytical counts, not cycles or measured time. See docs/MITIGATION.md.
"""

import argparse
import shlex
import sys
import time
from pathlib import Path

import torch

from systolic_drift.experiment import (
    experiment_id,
    load_prompts_jsonl,
    tokenize_prompts,
)
from systolic_drift.mitigation import (
    FAMILIES_BY_NAME,
    MitigationSpec,
    build_mitigation_manifest,
    run_mitigation,
    split_holdout,
)
from systolic_drift.mitigation_reporting import write_artifacts
from systolic_drift.pareto import DEFAULT_BUDGETS, parse_budget
from systolic_drift.plans import decoder_units
from systolic_drift.runtime import (
    PROJECTION_PATHS,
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
        "--prompts",
        type=Path,
        default=REPO_ROOT / "prompts" / "smoke_v0_2.jsonl",
        help="calibration prompts (plans are selected on these)",
    )
    p.add_argument(
        "--holdout-prompts",
        type=Path,
        default=REPO_ROOT / "prompts" / "batch_v0_3.jsonl",
        help="held-out prompts; any sharing an id or text with the calibration set is dropped",
    )
    p.add_argument("--no-holdout", action="store_true")
    p.add_argument("--max-seq-len", type=int, default=32)
    p.add_argument(
        "--families",
        type=_str_list,
        default=tuple(FAMILIES_BY_NAME),
        help=f"comma-separated subset of {','.join(FAMILIES_BY_NAME)}",
    )
    p.add_argument(
        "--layers",
        type=_int_list,
        default=None,
        help="restrict the scope (default: all)",
    )
    p.add_argument(
        "--projections",
        type=_str_list,
        default=None,
        help=f"restrict the scope to a subset of {','.join(PROJECTION_PATHS)}",
    )
    p.add_argument(
        "--budget",
        action="append",
        default=None,
        help="LABEL:MAX_KL_MEAN:MAX_FLIP_RATE (repeatable; replaces the defaults: "
        + ", ".join(
            f"{b.label}:{b.max_kl_mean:g}:{b.max_flip_rate:g}" for b in DEFAULT_BUDGETS
        )
        + ")",
    )
    p.add_argument(
        "--no-floor", action="store_true", help="skip the FP32/FP64 noise-floor plan"
    )
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--max-plans", type=int, default=96)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-deterministic-algorithms", action="store_true")
    p.add_argument("--store-prompt-text", action="store_true")
    p.add_argument("--no-figures", action="store_true")
    p.add_argument(
        "--output-root", type=Path, default=REPO_ROOT / "results" / "mitigation"
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    unknown = [f for f in args.families if f not in FAMILIES_BY_NAME]
    if unknown:
        print(
            f"Unknown families {unknown}; known: {list(FAMILIES_BY_NAME)}",
            file=sys.stderr,
        )
        return 2
    try:
        budgets = (
            tuple(parse_budget(b) for b in args.budget)
            if args.budget
            else DEFAULT_BUDGETS
        )
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    spec = MitigationSpec(
        families=tuple(FAMILIES_BY_NAME[f] for f in args.families),
        budgets=budgets,
        top_k=args.top_k,
        include_floor=not args.no_floor,
        max_plans=args.max_plans,
        notes={"command": shlex.join(["python", *sys.argv])},
    )
    spec.validate()  # fail before loading the model

    torch.manual_seed(args.seed)
    deterministic = not args.no_deterministic_algorithms
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(deterministic)
    try:
        model, tokenizer = load_hf_model(
            args.model_id, args.revision, args.dtype, args.device
        )
        total_units = len(decoder_units(model))
        scope = decoder_units(model, args.layers, args.projections)
        spec.validate(len(scope))
        cal = tokenize_prompts(
            tokenizer,
            load_prompts_jsonl(args.prompts),
            args.max_seq_len,
            args.store_prompt_text,
        )
        hold = []
        if not args.no_holdout:
            hold = tokenize_prompts(
                tokenizer,
                load_prompts_jsonl(args.holdout_prompts),
                args.max_seq_len,
                args.store_prompt_text,
            )
        kept, dropped = split_holdout(cal, hold)
        print(
            f"scope {len(scope)}/{total_units} projections; calibration "
            f"{[len(p.input_ids) for p in cal]} tokens; held-out {len(kept)} prompts "
            f"(dropped as overlapping: {dropped}); {spec.num_plans(len(scope))} plans"
        )
        t0 = time.perf_counter()
        results = run_mitigation(model, scope, cal, hold, spec)
        elapsed = time.perf_counter() - t0
    finally:
        torch.use_deterministic_algorithms(previous)

    manifest = build_mitigation_manifest(
        model=model,
        model_id=args.model_id,
        requested_revision=args.revision,
        resolved_revision=resolve_model_revision(args.model_id, args.revision),
        model_dtype=args.dtype,
        device=args.device,
        calibration=cal,
        holdout=kept,
        max_seq_len=args.max_seq_len,
        scope=scope,
        total_units=total_units,
        spec=spec,
        seed=args.seed,
        deterministic_algorithms=deterministic,
        tokenizer_info={
            "class": type(tokenizer).__name__,
            "add_special_tokens": True,
            "bos_token_id": getattr(tokenizer, "bos_token_id", None),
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
    print(f"Completed {len(results['plans'])} plan evaluations in {elapsed:.1f}s")
    for s in results["selections"]:
        print(
            f"  {s['family']:>18} {s['budget']:>8}: {s['plan_id']} "
            f"(held-out ok: {s.get('holdout_satisfied')})"
        )
    print(f"Results: {out_dir}")
    return 0 if not results["skipped"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
