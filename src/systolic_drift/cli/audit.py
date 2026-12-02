"""``systolic-drift audit``: teacher-forced log-probability conformance of execution paths (v1.0).

Scores identical token sequences with identical weights on a reference path and one or more
candidate paths, and reports per-token ``delta = logp_ref - logp_cand``, the implied importance
ratio ``exp(-delta)``, sequence-level deltas, KL, greedy flips and top-k overlap.

A path is ``key=value`` pairs: ``device`` (cpu, mps), ``dtype`` (float32, bfloat16, float16),
``prefill`` (``full`` = one forward without KV cache; ``N`` = KV-cache prefill in chunks of N,
``1`` = token-by-token decode) and ``emulate`` (a configuration label applied to every decoder
projection; see ``systolic-drift configs``). A candidate may be prefixed with ``LABEL:``.

Examples::

    systolic-drift audit --candidate bf16:dtype=bfloat16
    systolic-drift audit --generate-tokens 16 \\
        --candidate decode:prefill=1 --candidate bf16_decode:dtype=bfloat16,prefill=1
    systolic-drift audit --candidate mps:device=mps \\
        --candidate bf16acc:emulate=bf16_bf16acc_chunk16_rne

Inference only. Measures numerical execution mismatch, not stale-policy effects.
Methodology: docs/methods/logprob-conformance.md.
"""

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from systolic_drift.cli._common import (
    DEFAULT_MODEL_ID,
    DEFAULT_RESULTS_DIR,
    add_html_arg,
    announce_outputs,
    invocation,
    packaged_prompts,
    torch_determinism,
)
from systolic_drift.errors import user_input

NAME = "audit"
SUMMARY = (
    "per-token log-prob conformance of candidate execution paths vs a reference (v1.0)"
)
DEFAULT_REFERENCE = "device=cpu,dtype=float32,prefill=full"


def _auto_label(spec_text: str) -> str:
    return (
        "-".join(
            part.split("=", 1)[1]
            for part in spec_text.split(",")
            if "=" in part and part.strip()
        )
        or "candidate"
    )


def parse_candidate(text: str, index: int) -> tuple[str, str]:
    """``LABEL:SPEC`` or ``SPEC`` -> (label, spec)."""
    if ":" in text:
        label, spec = (s.strip() for s in text.split(":", 1))
        if not label:
            raise ValueError(f"Empty label in candidate '{text}'")
        return label, spec
    return f"{_auto_label(text)}" if text.strip() else f"candidate{index}", text


def add_arguments(p: argparse.ArgumentParser, output_root: Path) -> None:
    from systolic_drift.model_metrics import DEFAULT_RATIO_THRESHOLDS

    p.add_argument(
        "--model-id",
        "--model",
        default=DEFAULT_MODEL_ID,
        help="Hugging Face model id or local checkpoint directory (Llama family only)",
    )
    p.add_argument(
        "--revision", default=None, help="Hub revision (branch, tag or commit)"
    )
    p.add_argument("--prompts", type=Path, default=packaged_prompts("batch_v0_3.jsonl"))
    p.add_argument("--max-seq-len", type=int, default=32)
    p.add_argument(
        "--reference",
        default=DEFAULT_REFERENCE,
        help=f"reference path (default {DEFAULT_REFERENCE})",
    )
    p.add_argument(
        "--candidate",
        action="append",
        required=True,
        help="candidate path, [LABEL:]key=value,... (repeatable)",
    )
    p.add_argument(
        "--generate-tokens",
        type=int,
        default=0,
        help="greedy tokens appended to each prompt on the reference path before scoring",
    )
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument(
        "--ratio-threshold",
        type=float,
        action="append",
        default=None,
        help="report the fraction of tokens with |ratio - 1| > EPS (repeatable; default "
        + ", ".join(f"{e:g}" for e in DEFAULT_RATIO_THRESHOLDS)
        + ")",
    )
    p.add_argument("--no-repeat-check", action="store_true")
    p.add_argument("--max-host-logit-elements", type=int, default=64_000_000)
    p.add_argument(
        "--threads", type=int, default=None, help="torch.set_num_threads (CPU)"
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-deterministic-algorithms", action="store_true")
    p.add_argument("--store-prompt-text", action="store_true")
    p.add_argument("--no-figures", action="store_true")
    p.add_argument("--output-root", type=Path, default=output_root)
    add_html_arg(p)


def run(
    args: argparse.Namespace, argv: Sequence[str] | None
) -> tuple[int, Path | None]:
    import torch

    from systolic_drift.conformance import ConformanceSpec, parse_path, run_conformance
    from systolic_drift.conformance_reporting import (
        build_conformance_manifest,
        write_artifacts,
    )
    from systolic_drift.experiment import (
        experiment_id,
        load_prompts_jsonl,
        tokenize_prompts,
    )
    from systolic_drift.model_metrics import DEFAULT_RATIO_THRESHOLDS
    from systolic_drift.runtime import (
        load_hf_model,
        load_tokenizer,
        resolve_model_revision,
        tokenizer_metadata,
    )

    with user_input():
        reference = parse_path(args.reference, "reference")
        candidates = []
        for i, text in enumerate(args.candidate):
            label, spec_text = parse_candidate(text, i)
            candidates.append(parse_path(spec_text, label))
        spec = ConformanceSpec(
            reference=reference,
            candidates=tuple(candidates),
            top_k=args.top_k,
            ratio_thresholds=tuple(args.ratio_threshold or DEFAULT_RATIO_THRESHOLDS),
            repeat_check=not args.no_repeat_check,
            max_host_logit_elements=args.max_host_logit_elements,
        )
        spec.validate()
        if args.generate_tokens < 0:
            raise ValueError("--generate-tokens must be >= 0")
    if args.threads is not None:
        if args.threads < 1:
            print("--threads must be >= 1", file=sys.stderr)
            return 2, None
        torch.set_num_threads(args.threads)

    def load(device: str, dtype: str) -> torch.nn.Module:
        print(f"loading {args.model_id} on {device} in {dtype}")
        return load_hf_model(args.model_id, args.revision, dtype, device)[0]

    deterministic = not args.no_deterministic_algorithms
    with torch_determinism(args.seed, deterministic):
        tokenizer = load_tokenizer(args.model_id, args.revision)
        with user_input():
            prompts = tokenize_prompts(
                tokenizer,
                load_prompts_jsonl(args.prompts),
                args.max_seq_len,
                args.store_prompt_text,
            )
        print(
            f"{len(prompts)} prompts, tokens {[len(p.input_ids) for p in prompts]}, "
            f"{len(candidates)} candidate paths, {args.generate_tokens} generated tokens"
        )
        t0 = time.perf_counter()
        results = run_conformance(load, prompts, spec, args.generate_tokens)
        elapsed = time.perf_counter() - t0

    manifest = build_conformance_manifest(
        results=results,
        model_id=args.model_id,
        requested_revision=args.revision,
        resolved_revision=resolve_model_revision(args.model_id, args.revision),
        prompts=prompts,
        max_seq_len=args.max_seq_len,
        spec=spec,
        generate_tokens=args.generate_tokens,
        seed=args.seed,
        deterministic_algorithms=deterministic,
        tokenizer_info=tokenizer_metadata(tokenizer),
        notes=invocation(NAME, argv),
    )
    manifest["measured_experiment_wall_time_s"] = round(elapsed, 3)
    out_dir = write_artifacts(
        results,
        manifest,
        args.output_root,
        experiment_id(manifest),
        not args.no_figures,
    )
    for c in results["comparisons"]:
        t = c["summary"]["token"]
        print(
            f"  {c['candidate']:>16}: valid={c['valid']} max|delta|={t['delta_max_abs']:.3e} "
            f"ratio [{t['ratio_min']:.6f}, {t['ratio_max']:.6f}]"
        )
    print(f"Completed in {elapsed:.1f}s")
    announce_outputs(out_dir, args.html)
    return (0 if all(c["valid"] for c in results["comparisons"]) else 1), out_dir


def main(
    argv: Sequence[str] | None = None,
    output_root: Path = DEFAULT_RESULTS_DIR / "conformance",
    prog: str | None = None,
) -> int:
    p = argparse.ArgumentParser(
        prog=prog, description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    add_arguments(p, output_root)
    args = p.parse_args(argv)
    return run(args, argv)[0]
