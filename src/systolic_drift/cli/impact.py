"""``systolic-drift impact``: model-level impact of one replaced projection (v0.2, v0.4 sets).

Examples (CPU, FP32 reference)::

    systolic-drift impact --layers 0,15,29 --projections q_proj,v_proj,o_proj,down_proj
    systolic-drift impact --config-set v0.4 --projections q_proj,down_proj \\
        --max-interventions 108

Without ``--layers`` the first, middle and last decoder layers of the loaded model are used
(0, 15, 29 on SmolLM2-135M). Inference only. One projection is replaced per run; baseline, control and intervention
executions share prompts and model. Methodology: docs/methods/projection-impact.md,
docs/methods/arithmetic-formats.md.
"""

import argparse
import dataclasses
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
from systolic_drift.errors import user_input

NAME = "impact"
SUMMARY = (
    "replace one projection with an emulated result and measure the final logits (v0.2)"
)


def add_arguments(p: argparse.ArgumentParser, output_root: Path) -> None:
    from systolic_drift.config_sets import CONFIG_SETS
    from systolic_drift.runtime import PROJECTION_PATHS

    add_model_args(p)
    p.add_argument("--prompts", type=Path, default=packaged_prompts("smoke_v0_2.jsonl"))
    p.add_argument("--max-seq-len", type=int, default=32)
    p.add_argument(
        "--layers",
        type=int_list,
        default=None,
        help="comma-separated decoder layer indices (default: first, middle and last)",
    )
    p.add_argument(
        "--projections",
        type=str_list,
        default=("q_proj", "v_proj", "o_proj", "down_proj"),
        help=f"comma-separated subset of {','.join(PROJECTION_PATHS)}",
    )
    p.add_argument(
        "--config-set",
        choices=tuple(CONFIG_SETS),
        default="v0.2",
        help="named configuration set (default v0.2; v0.4 is the union of the v0.4-* sets)",
    )
    p.add_argument(
        "--configs",
        type=str_list,
        default=None,
        help="comma-separated subset of the chosen set's labels (default: all); "
        "see `systolic-drift configs`",
    )
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--control-atol", type=float, default=0.0)
    p.add_argument("--max-interventions", type=int, default=64)
    add_run_args(p, output_root)


def default_layers(num_layers: int) -> tuple[int, ...]:
    """First, middle and last decoder layer, deduplicated and sorted."""
    return tuple(sorted({0, num_layers // 2, num_layers - 1}))


def run(
    args: argparse.Namespace, argv: Sequence[str] | None
) -> tuple[int, Path | None]:
    from systolic_drift.config_sets import CONFIG_SETS
    from systolic_drift.experiment import (
        ExperimentSpec,
        build_manifest,
        experiment_id,
        load_prompts_jsonl,
        run_model_impact,
        tokenize_prompts,
    )
    from systolic_drift.reporting import write_artifacts
    from systolic_drift.runtime import (
        load_hf_model,
        num_decoder_layers,
        resolve_model_revision,
    )

    by_label = {c.label: c for c in CONFIG_SETS[args.config_set]}
    labels = args.configs if args.configs is not None else tuple(by_label)
    unknown = [c for c in labels if c not in by_label]
    if unknown:
        print(
            f"Unknown config labels {unknown} for set {args.config_set}; "
            f"known: {list(by_label)}",
            file=sys.stderr,
        )
        return 2, None

    spec = ExperimentSpec(
        # Placeholder until the model is loaded and its depth is known.
        layers=(0,) if args.layers is None else args.layers,
        projections=args.projections,
        configs=tuple(by_label[c] for c in labels),
        top_k=args.top_k,
        control_atol=args.control_atol,
        max_interventions=args.max_interventions,
        notes={**invocation(NAME, argv), "config_set": args.config_set},
    )
    with user_input():
        spec.validate()  # fail before loading the model

    deterministic = not args.no_deterministic_algorithms
    with torch_determinism(args.seed, deterministic):
        with user_input():
            prompts = load_prompts_jsonl(args.prompts)
        model, tokenizer = load_hf_model(
            args.model_id, args.revision, args.dtype, args.device
        )
        num_layers = num_decoder_layers(model)
        if args.layers is None:
            spec = dataclasses.replace(spec, layers=default_layers(num_layers))
        with user_input():
            spec.validate(num_layers)
            tokenized = tokenize_prompts(
                tokenizer, prompts, args.max_seq_len, args.store_prompt_text
            )
        print(
            f"{len(tokenized)} prompts, tokens per prompt "
            f"{[len(p.input_ids) for p in tokenized]}, {spec.num_interventions} interventions"
        )
        t0 = time.perf_counter()
        results = run_model_impact(model, tokenized, spec)
        elapsed = time.perf_counter() - t0

    manifest = build_manifest(
        model=model,
        model_id=args.model_id,
        requested_revision=args.revision,
        resolved_revision=resolve_model_revision(args.model_id, args.revision),
        model_dtype=args.dtype,
        device=args.device,
        prompts=tokenized,
        max_seq_len=args.max_seq_len,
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
    ok = sum(r["status"] == "ok" for r in results["interventions"])
    print(
        f"Completed {ok}/{len(results['interventions'])} interventions in {elapsed:.1f}s"
    )
    announce_outputs(out_dir, args.html)
    return 0, out_dir


def main(
    argv: Sequence[str] | None = None,
    output_root: Path = DEFAULT_RESULTS_DIR / "model_impact",
    prog: str | None = None,
) -> int:
    p = argparse.ArgumentParser(
        prog=prog, description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    add_arguments(p, output_root)
    args = p.parse_args(argv)
    return run(args, argv)[0]
