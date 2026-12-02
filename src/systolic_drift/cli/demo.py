"""``systolic-drift demo``: the whole method in one offline run on a random-weight model (v1.1).

Builds a small seeded random-weight Llama (4 decoder layers, hidden size 128) and a byte-level
tokenizer in memory, so nothing is downloaded, then runs four experiments with the same code as
the full commands:

1. execution-path audit: KV-cache decode and BF16 versus the FP32 full-forward reference;
2. batch invariance across batch size, request order, padding, composition and chunked prefill;
3. a format ladder (BF16, FP8 E4M3, MXFP8, MXFP4, NVFP4) for one projection;
4. a selective-precision search over BF16 accumulation plans under the declared error budgets.

    systolic-drift demo
    systolic-drift demo --html
    systolic-drift demo --output-root out --no-figures --seed 1

The weights are random, so the numbers demonstrate the method and are not findings about real
LLMs. All arithmetic is software emulation on CPU; no result is a hardware measurement. To run the
same experiments on a real checkpoint, see docs/bring-your-own-model.md.
"""

import argparse
import csv
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from systolic_drift.cli._common import (
    DEFAULT_RESULTS_DIR,
    add_html_arg,
    announce_outputs,
    invocation,
    packaged_prompts,
    torch_determinism,
)

NAME = "demo"
SUMMARY = (
    "run audit, batch-audit, a format ladder and mitigate on a random model, offline"
)

MISSION = (
    "SystolicDrift measures how arithmetic choices (operand format, accumulator precision, "
    "reduction order, batch shape, execution path) change the numerics of LLM inference. "
    "All arithmetic is software emulation on CPU or MPS. No result is a hardware measurement."
)
RANDOM_WEIGHTS_NOTE = (
    "The model has random weights, so these numbers demonstrate the method and are not "
    "findings about real LLMs."
)
DEMO_MODEL_ID = "systolic-drift-demo/random-llama"
SCHEMA_VERSION = "1.1"

# The demo model. Five times the default initializer range (0.02), so the next-token
# distributions are not near-uniform; still random weights. Larger ranges make the random network
# so error-sensitive that no accumulator plan meets the moderate budget.
DEMO_ARCH: dict[str, Any] = {
    "num_hidden_layers": 4,
    "hidden_size": 128,
    "intermediate_size": 256,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "max_position_embeddings": 128,
    "tie_word_embeddings": True,
    "initializer_range": 0.1,
    "rms_norm_eps": 1e-5,
}
SPECIAL_TOKENS = ("<s>", "</s>")  # BOS = 0, EOS (also used as padding) = 1

MAX_SEQ_LEN = 32
GENERATE_TOKENS = 8
AUDIT_CANDIDATES = (
    ("decode", "prefill=1"),
    ("bf16", "dtype=bfloat16"),
    ("bf16_decode", "dtype=bfloat16,prefill=1"),
)
# One partner per operand format; FP64 accumulation everywhere, so only the format changes.
FORMAT_LADDER = (
    ("bf16_fp64acc", "BF16"),
    ("fp8t_fp64acc", "FP8 E4M3 (per-tensor scale)"),
    ("mxfp8e4m3_fp64acc", "MXFP8 E4M3"),
    ("mxfp4_fp64acc", "MXFP4"),
    ("nvfp4_fp64acc", "NVFP4"),
)
LADDER_PROJECTION = "down_proj"
MITIGATION_FAMILY = "bf16-accumulation"

SECTION_DIRS = {
    "audit": "audit",
    "batch": "batch_audit",
    "formats": "formats",
    "mitigation": "mitigate",
}
SECTION_FIGURES = {
    "audit": ("delta_vs_logp.png", "ratio_deviation.png"),
    "batch": ("logit_deviation_by_context.png",),
    "formats": ("projection_vs_logit_error.png",),
    "mitigation": (f"pareto_{MITIGATION_FAMILY}.png",),
}


# --------------------------------------------------------------------------------------------
# Model and tokenizer
# --------------------------------------------------------------------------------------------


def _bytes_to_unicode() -> dict[int, str]:
    """GPT-2 byte-to-printable-character map used by byte-level BPE."""
    bs = [
        *range(ord("!"), ord("~") + 1),
        *range(ord("¡"), ord("¬") + 1),
        *range(ord("®"), ord("ÿ") + 1),
    ]
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs, strict=True)}


def build_tokenizer() -> Any:
    """Byte-level tokenizer: token id ``2 + byte`` for each UTF-8 byte, ``<s>`` prepended.

    No merges, so every text tokenises without unknown tokens and nothing has to be downloaded.
    """
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast

    vocab = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
    for b, ch in sorted(_bytes_to_unicode().items()):
        vocab[ch] = len(SPECIAL_TOKENS) + b
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False, use_regex=False
    )
    tok.decoder = decoders.ByteLevel()
    tok.post_processor = processors.TemplateProcessing(
        single="<s> $A", special_tokens=[("<s>", 0)]
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=tok, bos_token="<s>", eos_token="</s>", pad_token="</s>"
    )


def vocab_size() -> int:
    return len(SPECIAL_TOKENS) + 256


def build_model(seed: int, dtype: str = "float32", device: str = "cpu") -> Any:
    """The seeded random-weight demo Llama in eval mode. Same seed, same weights.

    Weights are initialised in FP32 and then cast, so every dtype holds the same values rounded.
    The global torch RNG is left untouched.
    """
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    from systolic_drift.runtime import SUPPORTED_MODEL_DTYPES, resolve_device

    cfg = LlamaConfig(
        vocab_size=vocab_size(),
        bos_token_id=0,
        eos_token_id=1,
        pad_token_id=1,
        **DEMO_ARCH,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = LlamaForCausalLM(cfg)
    model.eval()
    return model.to(resolve_device(device), SUPPORTED_MODEL_DTYPES[dtype])


# --------------------------------------------------------------------------------------------
# Command
# --------------------------------------------------------------------------------------------


def add_arguments(p: argparse.ArgumentParser, output_root: Path) -> None:
    p.add_argument(
        "--seed",
        type=int,
        default=0,
        help="seeds the random weights and torch (default 0)",
    )
    p.add_argument("--no-figures", action="store_true")
    p.add_argument("--output-root", type=Path, default=output_root)
    add_html_arg(p)


def _sci(x: Any) -> str:
    return "n/a" if x is None else f"{x:.2e}"


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _md_table(header: Sequence[str], rows: list[Sequence[Any]]) -> list[str]:
    def cell(x: Any) -> str:
        return str(x).replace("|", "\\|")

    out = [
        "| " + " | ".join(cell(h) for h in header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    out += ["| " + " | ".join(cell(c) for c in r) + " |" for r in rows]
    return out


def _text_table(header: Sequence[str], rows: list[Sequence[Any]]) -> list[str]:
    cols = list(zip(*([header, *rows]), strict=True))
    widths = [max(len(str(c)) for c in col) for col in cols]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    return [
        "  " + fmt.format(*header),
        *("  " + fmt.format(*map(str, r)) for r in rows),
    ]


def run(
    args: argparse.Namespace, argv: Sequence[str] | None
) -> tuple[int, Path | None]:

    from systolic_drift.batch_invariance import (
        BatchInvarianceSpec,
        build_batch_manifest,
        build_requests,
        run_batch_invariance,
    )
    from systolic_drift.batch_reporting import write_artifacts as write_batch
    from systolic_drift.config_sets import CONFIG_SETS
    from systolic_drift.conformance import ConformanceSpec, parse_path, run_conformance
    from systolic_drift.conformance_reporting import (
        build_conformance_manifest,
    )
    from systolic_drift.conformance_reporting import (
        write_artifacts as write_conformance,
    )
    from systolic_drift.experiment import (
        ExperimentSpec,
        build_manifest,
        environment_metadata,
        experiment_id,
        git_state,
        load_prompts_jsonl,
        package_version,
        run_model_impact,
        tokenize_prompts,
    )
    from systolic_drift.mitigation import (
        FAMILIES_BY_NAME,
        MitigationSpec,
        build_mitigation_manifest,
        run_mitigation,
        split_holdout,
    )
    from systolic_drift.mitigation_reporting import write_artifacts as write_mitigation
    from systolic_drift.pareto import DEFAULT_BUDGETS
    from systolic_drift.plans import decoder_units
    from systolic_drift.runtime import tokenizer_metadata

    seed = args.seed
    figures = not args.no_figures
    notes = invocation(NAME, argv)
    deterministic = True
    t_start = time.perf_counter()

    print(f"SystolicDrift demo: random-weight Llama, seed {seed}")
    print(f"  {RANDOM_WEIGHTS_NOTE}")
    print(
        "  All arithmetic is software emulation on CPU. No result is a hardware measurement."
    )

    tokenizer = build_tokenizer()
    tok_info = {**tokenizer_metadata(tokenizer), "kind": "byte-level, no merges"}
    batch_prompts = tokenize_prompts(
        tokenizer, load_prompts_jsonl(packaged_prompts("batch_v0_3.jsonl")), MAX_SEQ_LEN
    )
    smoke_prompts = tokenize_prompts(
        tokenizer, load_prompts_jsonl(packaged_prompts("smoke_v0_2.jsonl")), MAX_SEQ_LEN
    )
    base_manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "demo",
        "systolic_drift_version": package_version(),
        "git": git_state(),
        "environment": environment_metadata("cpu", deterministic),
        "model": {
            "model_id": DEMO_MODEL_ID,
            "random_weights": True,
            "weights_seed": seed,
            "resolved_revision": None,
            "model_type": "llama",
            "dtype": "float32",
            "vocab_size": vocab_size(),
            **DEMO_ARCH,
            "tokenizer": tok_info,
        },
        "workload": {
            "max_seq_len": MAX_SEQ_LEN,
            "prompt_sets": ["batch_v0_3.jsonl", "smoke_v0_2.jsonl"],
            "audit_generate_tokens": GENERATE_TOKENS,
        },
        "spec": {
            "audit_candidates": [f"{label}:{spec}" for label, spec in AUDIT_CANDIDATES],
            "format_ladder": [label for label, _ in FORMAT_LADDER],
            "ladder_projection": LADDER_PROJECTION,
            "mitigation_family": MITIGATION_FAMILY,
            "budgets": [
                {
                    "label": b.label,
                    "max_kl_mean": b.max_kl_mean,
                    "max_flip_rate": b.max_flip_rate,
                }
                for b in DEFAULT_BUDGETS
            ],
            "notes": notes,
        },
        "seed": seed,
        "disclaimer": f"{MISSION} {RANDOM_WEIGHTS_NOTE}",
    }
    exp_id = experiment_id(base_manifest)
    out_dir = Path(args.output_root) / f"experiment_{exp_id}"
    out_dir.mkdir(parents=True, exist_ok=False)
    sub_notes = {**notes, "demo_section_of": f"experiment_{exp_id}"}
    timings: dict[str, float] = {}
    sections: dict[str, Path] = {}

    with torch_determinism(seed, deterministic):
        model = build_model(seed)
        num_layers = len(model.model.layers)

        # 1. Execution-path audit -------------------------------------------------------------
        t0 = time.perf_counter()
        spec_a = ConformanceSpec(
            reference=parse_path("device=cpu,dtype=float32,prefill=full", "reference"),
            candidates=tuple(parse_path(s, label) for label, s in AUDIT_CANDIDATES),
        )
        spec_a.validate()
        audit = run_conformance(
            lambda device, dtype: build_model(seed, dtype, device),
            batch_prompts,
            spec_a,
            GENERATE_TOKENS,
        )
        manifest_a = build_conformance_manifest(
            results=audit,
            model_id=DEMO_MODEL_ID,
            requested_revision=None,
            resolved_revision=None,
            prompts=batch_prompts,
            max_seq_len=MAX_SEQ_LEN,
            spec=spec_a,
            generate_tokens=GENERATE_TOKENS,
            seed=seed,
            deterministic_algorithms=deterministic,
            tokenizer_info=tok_info,
            notes=sub_notes,
        )
        timings["audit"] = time.perf_counter() - t0
        manifest_a["measured_experiment_wall_time_s"] = round(timings["audit"], 3)
        sections["audit"] = write_conformance(
            audit,
            manifest_a,
            out_dir / SECTION_DIRS["audit"],
            experiment_id(manifest_a),
            figures,
        )

        # 2. Batch invariance -----------------------------------------------------------------
        t0 = time.perf_counter()
        spec_b = BatchInvarianceSpec(notes=sub_notes)
        spec_b.validate(len(batch_prompts))
        _, _, t_eq = build_requests(batch_prompts, spec_b.equal_len)
        pad_id = int(tokenizer.pad_token_id)
        batch = run_batch_invariance(model, batch_prompts, spec_b, pad_id)
        manifest_b = build_batch_manifest(
            model=model,
            model_id=DEMO_MODEL_ID,
            requested_revision=None,
            resolved_revision=None,
            model_dtype="float32",
            device="cpu",
            prompts=batch_prompts,
            max_seq_len=MAX_SEQ_LEN,
            spec=spec_b,
            pad_token_id=pad_id,
            equal_len=t_eq,
            seed=seed,
            deterministic_algorithms=deterministic,
            tokenizer_info=tok_info,
        )
        timings["batch"] = time.perf_counter() - t0
        manifest_b["measured_experiment_wall_time_s"] = round(timings["batch"], 3)
        sections["batch"] = write_batch(
            batch,
            manifest_b,
            out_dir / SECTION_DIRS["batch"],
            experiment_id(manifest_b),
            figures,
        )

        # 3. Format ladder --------------------------------------------------------------------
        t0 = time.perf_counter()
        by_label = {c.label: c for c in CONFIG_SETS["v0.4-formats"]}
        ladder_layer = num_layers // 2
        spec_f = ExperimentSpec(
            layers=(ladder_layer,),
            projections=(LADDER_PROJECTION,),
            configs=tuple(by_label[label] for label, _ in FORMAT_LADDER),
            notes={**sub_notes, "config_set": "v0.4-formats"},
        )
        spec_f.validate(num_layers)
        formats = run_model_impact(model, smoke_prompts, spec_f)
        manifest_f = build_manifest(
            model=model,
            model_id=DEMO_MODEL_ID,
            requested_revision=None,
            resolved_revision=None,
            model_dtype="float32",
            device="cpu",
            prompts=smoke_prompts,
            max_seq_len=MAX_SEQ_LEN,
            spec=spec_f,
            seed=seed,
            deterministic_algorithms=deterministic,
            tokenizer_info=tok_info,
        )
        timings["formats"] = time.perf_counter() - t0
        manifest_f["measured_experiment_wall_time_s"] = round(timings["formats"], 3)
        sections["formats"] = write_impact(
            formats, manifest_f, out_dir / SECTION_DIRS["formats"], figures
        )

        # 4. Selective precision --------------------------------------------------------------
        t0 = time.perf_counter()
        spec_m = MitigationSpec(
            families=(FAMILIES_BY_NAME[MITIGATION_FAMILY],),
            budgets=DEFAULT_BUDGETS,
            notes=sub_notes,
        )
        scope = decoder_units(model)
        spec_m.validate(len(scope))
        kept, _ = split_holdout(smoke_prompts, batch_prompts)
        mitigation = run_mitigation(model, scope, smoke_prompts, batch_prompts, spec_m)
        manifest_m = build_mitigation_manifest(
            model=model,
            model_id=DEMO_MODEL_ID,
            requested_revision=None,
            resolved_revision=None,
            model_dtype="float32",
            device="cpu",
            calibration=smoke_prompts,
            holdout=kept,
            max_seq_len=MAX_SEQ_LEN,
            scope=scope,
            total_units=len(scope),
            spec=spec_m,
            seed=seed,
            deterministic_algorithms=deterministic,
            tokenizer_info=tok_info,
        )
        timings["mitigation"] = time.perf_counter() - t0
        manifest_m["measured_experiment_wall_time_s"] = round(timings["mitigation"], 3)
        sections["mitigation"] = write_mitigation(
            mitigation,
            manifest_m,
            out_dir / SECTION_DIRS["mitigation"],
            experiment_id(manifest_m),
            figures,
        )

    elapsed = time.perf_counter() - t_start
    tables = _section_tables(sections, ladder_layer, len(scope))
    for name, t in tables.items():
        _write_csv(out_dir / f"demo_{name}.csv", t["csv"])

    manifest = {
        "experiment_id": exp_id,
        **base_manifest,
        "sections": {k: str(v.relative_to(out_dir)) for k, v in sections.items()},
        "measured_section_wall_time_s": {k: round(v, 3) for k, v in timings.items()},
        "measured_experiment_wall_time_s": round(elapsed, 3),
    }
    summary = {
        "experiment_id": exp_id,
        "experiment": "demo",
        "random_weights": True,
        "checks": {name: t["ok"] for name, t in tables.items()},
        **{name: t["csv"] for name, t in tables.items()},
        "measured_wall_time_s": round(elapsed, 3),
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8"
    )
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8"
    )
    (out_dir / "report.md").write_text(
        _report_md(exp_id, seed, tables, sections, out_dir, timings, elapsed, figures),
        encoding="utf-8",
    )

    for name, t in tables.items():
        print()
        print(t["title"])
        for line in _text_table(t["header"], t["rows"]):
            print(line)
    print()
    print(
        "Section times: "
        + ", ".join(f"{k} {v:.1f}s" for k, v in timings.items())
        + f"; total {elapsed:.1f}s"
    )
    announce_outputs(out_dir, args.html)
    print(
        "Next: the same experiments on a real checkpoint, docs/bring-your-own-model.md "
        "(e.g. systolic-drift audit --model <dir or Hub id> --candidate bf16:dtype=bfloat16)"
    )
    return (0 if all(t["ok"] for t in tables.values()) else 1), out_dir


def write_impact(
    results: dict[str, Any], manifest: dict[str, Any], root: Path, figures: bool
) -> Path:
    from systolic_drift.experiment import experiment_id
    from systolic_drift.reporting import write_artifacts

    return write_artifacts(results, manifest, root, experiment_id(manifest), figures)


# --------------------------------------------------------------------------------------------
# Summaries
# --------------------------------------------------------------------------------------------


def _load_summary(section_dir: Path) -> dict[str, Any]:
    return json.loads((section_dir / "summary.json").read_text(encoding="utf-8"))


def _section_tables(
    sections: dict[str, Path], ladder_layer: int, scope_units: int
) -> dict[str, dict[str, Any]]:
    """Compact tables built from each section's ``summary.json``."""
    tables: dict[str, dict[str, Any]] = {}

    # 1. audit
    audit = _load_summary(sections["audit"])
    paths = dict(AUDIT_CANDIDATES)
    rows, csv_rows = [], []
    for c in audit["comparisons"]:
        t, d = c["token"], c["distribution"]
        rows.append(
            [
                c["candidate"],
                paths[c["candidate"]],
                _sci(t["delta_max_abs"]),
                f"{t['ratio_min']:.4f} to {t['ratio_max']:.4f}",
                _sci(d["kl_mean"]),
                f"{d['greedy_flip_count']}/{d['num_positions']}",
            ]
        )
        csv_rows.append(
            {
                "candidate": c["candidate"],
                "path": paths[c["candidate"]],
                "valid": c["valid"],
                "delta_max_abs": t["delta_max_abs"],
                "delta_mean_abs": t["delta_mean_abs"],
                "ratio_min": t["ratio_min"],
                "ratio_max": t["ratio_max"],
                "kl_mean": d["kl_mean"],
                "greedy_flip_count": d["greedy_flip_count"],
                "num_positions": d["num_positions"],
            }
        )
    tables["audit"] = {
        "title": "[1/4] Execution-path audit: per-token log-prob vs the CPU FP32 full forward "
        f"({audit['num_sequences']} prompts + {GENERATE_TOKENS} greedy tokens each, "
        f"{audit['num_scored_tokens']} scored tokens)",
        "header": [
            "candidate",
            "path",
            "max |delta|",
            "ratio range",
            "mean KL",
            "flips",
        ],
        "rows": rows,
        "csv": csv_rows,
        "ok": bool(audit["all_valid"]),
    }

    # 2. batch invariance
    batch = _load_summary(sections["batch"])
    rows, csv_rows = [], []
    for dim, by_base in batch["per_dimension"].items():
        s = by_base.get("vs_reference")
        if s is None:
            continue
        rows.append(
            [
                dim,
                f"{s['bitwise_equal']}/{s['comparisons']}",
                f"{s['positions_differing']}/{s['positions_compared']}",
                _sci(s["max_logit_abs_error"]),
                s["greedy_flips"],
            ]
        )
        csv_rows.append(
            {
                "dimension": dim,
                "baseline": "vs_reference",
                **{k: v for k, v in s.items() if k != "first_source_kind_counts"},
            }
        )
    tables["batch"] = {
        "title": "[2/4] Batch invariance: each request alone vs the same request in other "
        "contexts (FP32, CPU)",
        "header": [
            "dimension",
            "bitwise equal",
            "positions differing",
            "max |logit err|",
            "flips",
        ],
        "rows": rows,
        "csv": csv_rows,
        "ok": bool(batch["checks"]["all_contexts_run_to_run_deterministic"]),
    }

    # 3. format ladder
    formats = _load_summary(sections["formats"])
    names = dict(FORMAT_LADDER)
    rows, csv_rows = [], []
    for r in formats["interventions"]:
        rows.append(
            [
                names[r["config_label"]],
                _sci(r["injected_rel_l2"]),
                _sci(r["logit_rel_l2"]),
                _sci(r["kl_mean"]),
                r["greedy_flip_count"],
            ]
        )
        csv_rows.append(
            {
                "config_label": r["config_label"],
                "format": names[r["config_label"]],
                "layer_idx": r["layer_idx"],
                "projection": r["projection"],
                "injected_rel_l2": r["injected_rel_l2"],
                "logit_rel_l2": r["logit_rel_l2"],
                "kl_mean": r["kl_mean"],
                "greedy_flip_count": r["greedy_flip_count"],
            }
        )
    tables["formats"] = {
        "title": f"[3/4] Format ladder: layer {ladder_layer} {LADDER_PROJECTION} replaced by an "
        "emulated matmul (FP64 accumulation, so only the operand format changes)",
        "header": ["format", "projection rel L2", "logit rel L2", "mean KL", "flips"],
        "rows": rows,
        "csv": csv_rows,
        "ok": formats["interventions_skipped"] == 0,
    }

    # 4. selective precision
    mitigation = _load_summary(sections["mitigation"])
    rows, csv_rows = [], []
    for s in mitigation["selections"]:
        plan = s.get("plan_id")
        rows.append(
            [
                f"{s['budget']} (KL <= {s['max_kl_mean']:g}, flip rate <= {s['max_flip_rate']:g})",
                plan.split(".", 1)[-1] if plan else "none within budget",
                "n/a" if s.get("cost") is None else f"{s['cost']:.2f}",
                _sci(s.get("kl_mean")),
                s.get("holdout_satisfied"),
            ]
        )
        csv_rows.append(dict(s))
    tables["mitigation"] = {
        "title": "[4/4] Selective precision: cheapest BF16-accumulation plan per error budget "
        f"({scope_units} projections in scope; calibration, then held-out prompts)",
        "header": ["budget", "plan", "acc add bits/MAC", "mean KL", "held-out ok"],
        "rows": rows,
        "csv": csv_rows,
        "ok": not mitigation["skipped"],
    }
    return tables


def _report_md(
    exp_id: str,
    seed: int,
    tables: dict[str, dict[str, Any]],
    sections: dict[str, Path],
    out_dir: Path,
    timings: dict[str, float],
    elapsed: float,
    figures: bool,
) -> str:
    lines = [
        f"# SystolicDrift demo: {exp_id}",
        "",
        f"> {RANDOM_WEIGHTS_NOTE} {MISSION}",
        "",
        "## What ran",
        "",
        (
            f"- Model: random-weight Llama built in memory (seed {seed}): "
            f"{DEMO_ARCH['num_hidden_layers']} decoder layers, hidden size "
            f"{DEMO_ARCH['hidden_size']}, MLP {DEMO_ARCH['intermediate_size']}, "
            f"{DEMO_ARCH['num_attention_heads']} heads ({DEMO_ARCH['num_key_value_heads']} KV), "
            f"byte-level tokenizer ({vocab_size()} tokens). Nothing was downloaded."
        ),
        (
            f"- Prompts: the packaged `batch_v0_3.jsonl` and `smoke_v0_2.jsonl`, truncated to "
            f"{MAX_SEQ_LEN} byte tokens."
        ),
        (
            "- Each section is a normal result directory written by the same code as the full "
            "command, with its own `report.md`."
        ),
        "",
    ]
    links = {
        "audit": "systolic-drift audit",
        "batch": "systolic-drift batch-audit",
        "formats": "systolic-drift impact --config-set v0.4-formats",
        "mitigation": f"systolic-drift mitigate --families {MITIGATION_FAMILY}",
    }
    for name, t in tables.items():
        rel = sections[name].relative_to(out_dir).as_posix()
        lines += [f"## {t['title']}", ""]
        lines += _md_table(t["header"], t["rows"])
        lines += [
            "",
            (
                f"Full result: [`{rel}/report.md`]({rel}/report.md). Equivalent command on a real "
                f"model: `{links[name]}`. Time: {timings[name]:.1f} s."
            ),
            "",
        ]
        if figures:
            for fig in SECTION_FIGURES[name]:
                if (sections[name] / "figures" / fig).exists():
                    lines += [f"![{fig}]({rel}/figures/{fig})", ""]
    lines += [
        "## How to read this",
        "",
        (
            "- Section 1 compares execution paths that should compute the same function: KV-cache "
            "decode reorders the reduction, BF16 changes operand and accumulator precision."
        ),
        "- Section 2 checks whether a request's logits depend on what else is in the batch.",
        (
            "- Section 3 replaces one projection with an emulated matmul in each operand format and "
            "follows the error to the final logits."
        ),
        (
            "- Section 4 keeps BF16 operands everywhere and searches accumulator plans (BF16, "
            "chunked BF16, Kahan, FP32 in the most sensitive projections). It picks the cheapest "
            "plan within each declared error budget, then re-checks it on held-out prompts."
        ),
        "",
        (
            "Run `systolic-drift demo --html` for a single-file HTML version of this report, and see "
            "`docs/bring-your-own-model.md` to run the same commands on a real checkpoint."
        ),
        "",
        f"Measured wall time on this machine: {elapsed:.1f} s (not a hardware cost).",
        "",
    ]
    return "\n".join(lines)


def main(
    argv: Sequence[str] | None = None,
    output_root: Path = DEFAULT_RESULTS_DIR / "demo",
    prog: str | None = None,
) -> int:
    p = argparse.ArgumentParser(
        prog=prog, description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    add_arguments(p, output_root)
    return run(p.parse_args(argv), argv)[0]
