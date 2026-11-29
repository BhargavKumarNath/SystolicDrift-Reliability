"""Run the v0.2 model-level numerical impact experiment and write a result directory.

Example (CPU, FP32 reference, defaults from the v0.2 plan)::

    uv run python scripts/run_model_impact.py \
        --layers 0,15,29 --projections q_proj,v_proj,o_proj,down_proj

v0.4 arithmetic models (Hopper-inspired accumulation, MXFP4/MXFP8/NVFP4, mitigations)::

    uv run python scripts/run_model_impact.py --config-set v0.4 \
        --projections q_proj,down_proj --max-interventions 108 \
        --output-root results/arithmetic_impact

Inference only. One projection is replaced per run. See docs/MODEL_IMPACT.md and
docs/ARITHMETIC_MODELS.md.
"""

import argparse
import shlex
import sys
import time
from pathlib import Path

import torch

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
        "--prompts", type=Path, default=REPO_ROOT / "prompts" / "smoke_v0_2.jsonl"
    )
    p.add_argument("--max-seq-len", type=int, default=32)
    p.add_argument("--layers", type=_int_list, default=(0, 15, 29))
    p.add_argument(
        "--projections",
        type=_str_list,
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
        type=_str_list,
        default=None,
        help="comma-separated subset of the chosen set's labels (default: all). v0.4 labels:\n"
        + "\n".join(f"  {c.label}" for c in CONFIG_SETS["v0.4"]),
    )
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--control-atol", type=float, default=0.0)
    p.add_argument("--max-interventions", type=int, default=64)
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
    p.add_argument(
        "--output-root", type=Path, default=REPO_ROOT / "results" / "model_impact"
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    by_label = {c.label: c for c in CONFIG_SETS[args.config_set]}
    labels = args.configs if args.configs is not None else tuple(by_label)
    unknown = [c for c in labels if c not in by_label]
    if unknown:
        print(
            f"Unknown config labels {unknown} for set {args.config_set}; "
            f"known: {list(by_label)}",
            file=sys.stderr,
        )
        return 2

    spec = ExperimentSpec(
        layers=args.layers,
        projections=args.projections,
        configs=tuple(by_label[c] for c in labels),
        top_k=args.top_k,
        control_atol=args.control_atol,
        max_interventions=args.max_interventions,
        notes={
            "command": shlex.join(["python", *sys.argv]),
            "config_set": args.config_set,
        },
    )
    spec.validate()  # fail before loading the model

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
        print(
            f"{len(tokenized)} prompts, tokens per prompt "
            f"{[len(p.input_ids) for p in tokenized]}, {spec.num_interventions} interventions"
        )
        t0 = time.perf_counter()
        results = run_model_impact(model, tokenized, spec)
        elapsed = time.perf_counter() - t0
    finally:
        torch.use_deterministic_algorithms(previous)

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
    ok = sum(r["status"] == "ok" for r in results["interventions"])
    print(
        f"Completed {ok}/{len(results['interventions'])} interventions in {elapsed:.1f}s"
    )
    print(f"Results: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
