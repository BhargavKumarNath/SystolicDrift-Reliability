"""``systolic-drift mitigate``: mitigation and cost/accuracy optimisation (v0.5).

Default: every decoder projection in scope, all three strategy families, calibration on the
v0.2 smoke prompts, held-out validation on the v0.3 prompts not in the calibration set::

    systolic-drift mitigate --revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2
    systolic-drift mitigate --families weight-format
    systolic-drift mitigate --families bf16-accumulation --layers 0,29

Inference only. Every projection in the scope is replaced at once in each plan. Costs are
analytical counts, not cycles or measured time. See docs/methods/selective-precision.md.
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
    tokenizer_info,
    torch_determinism,
)
from systolic_drift.errors import UsageError, user_input

NAME = "mitigate"
SUMMARY = "find the cheapest evaluated execution plan within an error budget (v0.5)"


def add_arguments(p: argparse.ArgumentParser, output_root: Path) -> None:
    from systolic_drift.mitigation import FAMILIES_BY_NAME
    from systolic_drift.pareto import DEFAULT_BUDGETS
    from systolic_drift.runtime import PROJECTION_PATHS

    add_model_args(p)
    p.add_argument(
        "--prompts",
        type=Path,
        default=packaged_prompts("smoke_v0_2.jsonl"),
        help="calibration prompts (plans are selected on these)",
    )
    p.add_argument(
        "--holdout-prompts",
        type=Path,
        default=packaged_prompts("batch_v0_3.jsonl"),
        help="held-out prompts; any sharing an id or text with the calibration set is dropped",
    )
    p.add_argument("--no-holdout", action="store_true")
    p.add_argument("--max-seq-len", type=int, default=32)
    p.add_argument(
        "--families",
        type=str_list,
        default=tuple(FAMILIES_BY_NAME),
        help=f"comma-separated subset of {','.join(FAMILIES_BY_NAME)}",
    )
    p.add_argument("--layers", type=int_list, default=None, help="restrict the scope")
    p.add_argument(
        "--projections",
        type=str_list,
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
    add_run_args(p, output_root)


def run(
    args: argparse.Namespace, argv: Sequence[str] | None
) -> tuple[int, Path | None]:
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
    from systolic_drift.runtime import load_hf_model, resolve_model_revision

    unknown = [f for f in args.families if f not in FAMILIES_BY_NAME]
    if unknown:
        print(
            f"Unknown families {unknown}; known: {list(FAMILIES_BY_NAME)}",
            file=sys.stderr,
        )
        return 2, None
    with user_input():
        budgets = (
            tuple(parse_budget(b) for b in args.budget)
            if args.budget
            else DEFAULT_BUDGETS
        )
    spec = MitigationSpec(
        families=tuple(FAMILIES_BY_NAME[f] for f in args.families),
        budgets=budgets,
        top_k=args.top_k,
        include_floor=not args.no_floor,
        max_plans=args.max_plans,
        notes=invocation(NAME, argv),
    )
    with user_input():
        spec.validate()  # fail before loading the model

    deterministic = not args.no_deterministic_algorithms
    with torch_determinism(args.seed, deterministic):
        model, tokenizer = load_hf_model(
            args.model_id, args.revision, args.dtype, args.device
        )
        total_units = len(decoder_units(model))
        with user_input():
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
        tokenizer_info=tokenizer_info(tokenizer),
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
    announce_outputs(out_dir, args.html)
    return (0 if not results["skipped"] else 1), out_dir


def main(
    argv: Sequence[str] | None = None,
    output_root: Path = DEFAULT_RESULTS_DIR / "mitigation",
    prog: str | None = None,
) -> int:
    p = argparse.ArgumentParser(
        prog=prog, description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    add_arguments(p, output_root)
    args = p.parse_args(argv)
    try:  # scripts/run_mitigation.py enters here, not through systolic_drift.cli.main
        return run(args, argv)[0]
    except UsageError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
