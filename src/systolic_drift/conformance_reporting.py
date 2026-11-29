"""Write v1.0 log-probability conformance artifacts.

Output layout::

    <output_root>/experiment_<id>/
    ├── manifest.json          # model, revision, versions, paths, sequences (token ids), spec
    ├── summary.json           # determinism checks and per-candidate token/sequence/distribution
    ├── comparisons.csv        # one row per candidate: flattened summary
    ├── token_metrics.csv      # one row per (candidate, sequence, scored position)
    ├── sequence_metrics.csv   # one row per (candidate, sequence)
    ├── figures/*.png
    └── report.md

``delta_logp = logp_ref - logp_cand`` and ``ratio = exp(logp_cand - logp_ref)`` everywhere.
Measured wall-clock times are labelled ``wall`` and are never mixed with numerical metrics.
Raw prompt text is not written unless it was explicitly retained; token ids are written (they
are needed to reproduce the scored sequences and can be decoded with the tokenizer).
"""

from pathlib import Path
from typing import Any

from systolic_drift.conformance import (
    SCHEMA_VERSION,
    ConformanceSpec,
    path_spec_string,
)
from systolic_drift.experiment import (
    TokenizedPrompt,
    environment_metadata,
    git_state,
    package_version,
    prompt_records,
)
from systolic_drift.reporting import _fmt, _md_table, _write_csv, _write_json


def build_conformance_manifest(
    *,
    results: dict[str, Any],
    model_id: str,
    requested_revision: str | None,
    resolved_revision: str | None,
    prompts: list[TokenizedPrompt],
    max_seq_len: int,
    spec: ConformanceSpec,
    generate_tokens: int,
    seed: int,
    deterministic_algorithms: bool,
    tokenizer_info: dict[str, Any],
    notes: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Everything needed to reproduce the comparison. Raw prompt text only if retained."""
    devices = sorted({p.device for p in (spec.reference, *spec.candidates)})
    return {
        "schema_version": SCHEMA_VERSION,
        "experiment": "conformance",
        "systolic_drift_version": package_version(),
        "git": git_state(),
        "environment": environment_metadata(
            ",".join(devices), deterministic_algorithms
        ),
        "model": {
            "model_id": model_id,
            "requested_revision": requested_revision,
            "resolved_revision": resolved_revision,
            "architecture": results["architecture"],
            "tokenizer": tokenizer_info,
            "weights": "identical for every path (one checkpoint, cast to each path's dtype)",
        },
        "workload": {
            "evaluation": "teacher_forced",
            "batch_size": 1,
            "padding": "none (one sequence per forward pass)",
            "max_seq_len": max_seq_len,
            "generate_tokens": generate_tokens,
            "prompt_text_stored": any(p.text is not None for p in prompts),
            "prompts": prompt_records(prompts),
            "scored_sequences": results["sequences"],
        },
        "paths": {
            "reference": {
                **spec.reference.describe(),
                "spec": path_spec_string(spec.reference),
            },
            "candidates": [
                {**c.describe(), "spec": path_spec_string(c)} for c in spec.candidates
            ],
        },
        "definitions": {
            "delta_logp": "logp_ref(t) - logp_cand(t), float64 log-softmax of float32 logits",
            "ratio": "exp(logp_cand(t) - logp_ref(t))",
            "kl": "KL(P_ref || P_cand) per scored position, nats",
            "scope": "numerical execution mismatch only: identical weights and tokens, no "
            "stale-policy or asynchronous-rollout effects",
        },
        "spec": {
            "top_k": spec.top_k,
            "ratio_thresholds": list(spec.ratio_thresholds),
            "repeat_check": spec.repeat_check,
            "max_host_logit_elements": spec.max_host_logit_elements,
            "notes": notes or {},
        },
        "seed": seed,
    }


def _flat(prefix: str, d: dict[str, Any]) -> dict[str, Any]:
    return {f"{prefix}{k}": v for k, v in d.items()}


def comparison_rows(results: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for c in results["comparisons"]:
        cand = results["paths"][c["candidate"]]
        s = c["summary"]
        rows.append(
            {
                "candidate": c["candidate"],
                "reference": c["reference"],
                "valid": c["valid"],
                "device": cand["device"],
                "dtype": cand["dtype"],
                "prefill_chunk": cand["prefill_chunk"],
                "emulate": cand["emulate"],
                "candidate_deterministic": cand["determinism"]["bitwise_identical"],
                **_flat("token_", s["token"]),
                **_flat("seq_", s["sequence"]),
                **_flat("dist_", s["distribution"]),
                "wall_candidate_s": cand["measured_wall_time_s"],
            }
        )
    return rows


def build_summary(results: dict[str, Any], exp_id: str) -> dict[str, Any]:
    return {
        "experiment_id": exp_id,
        "experiment": "conformance",
        "num_sequences": len(results["sequences"]),
        "num_scored_tokens": sum(len(s["input_ids"]) - 1 for s in results["sequences"]),
        "determinism": {k: v["determinism"] for k, v in results["paths"].items()},
        "all_valid": all(c["valid"] for c in results["comparisons"]),
        "comparisons": [
            {
                "candidate": c["candidate"],
                "valid": c["valid"],
                "invalid_reasons": c["invalid_reasons"],
                **c["summary"],
            }
            for c in results["comparisons"]
        ],
        "measured_wall_time_s": {
            k: v["measured_wall_time_s"] for k, v in results["paths"].items()
        },
    }


def render_report(
    results: dict[str, Any],
    manifest: dict[str, Any],
    summary: dict[str, Any],
    figures: list[str],
) -> str:
    ref = manifest["paths"]["reference"]
    env = manifest["environment"]
    model = manifest["model"]
    thresholds = manifest["spec"]["ratio_thresholds"]
    lines = [
        f"# Log-probability conformance: {summary['experiment_id']}",
        "",
        "## 1. What was compared",
        "",
        (
            f"- Model: `{model['model_id']}` (revision `{model['resolved_revision']}`), identical "
            "weights on every path."
        ),
        (
            f"- Environment: Python {env['python']}, torch {env['torch']}, transformers "
            f"{env['transformers']}, {env['platform']}."
        ),
        (
            f"- {summary['num_sequences']} sequences, {summary['num_scored_tokens']} scored tokens "
            f"(teacher-forced; {manifest['workload']['generate_tokens']} greedy tokens generated "
            "per prompt on the reference path before scoring)."
        ),
        f"- Reference path `{ref['label']}`: `{ref['spec']}`; forward: {ref['forward_mode']}.",
        (
            "- Definitions: `delta = logp_ref - logp_cand`, `ratio = exp(logp_cand - logp_ref)`, "
            "KL(P_ref || P_cand), float64 log-softmax of float32 logits."
        ),
        (
            "- Scope: numerical execution mismatch only. Both paths use the same weights and the "
            "same tokens, so nothing here measures stale-policy or asynchronous-rollout mismatch."
        ),
        "",
        "## 2. Validity (run-to-run determinism, 2 executions per path)",
        "",
    ]
    det_rows = [
        [
            f"`{label}`",
            _fmt(p["determinism"]["bitwise_identical"]),
            _fmt(p["determinism"].get("logits_max_abs_diff")),
        ]
        for label, p in results["paths"].items()
    ]
    lines.append(_md_table(["Path", "Bitwise identical", "Max abs diff"], det_rows))
    lines += [
        "",
        (
            "Comparisons whose paths are not deterministic are listed with `valid = False` and are "
            "not interpreted."
        ),
        "",
        "## 3. Token-level conformance",
        "",
    ]
    tok_rows = []
    for c in results["comparisons"]:
        t = c["summary"]["token"]
        p = results["paths"][c["candidate"]]
        tok_rows.append(
            [
                f"`{c['candidate']}`",
                f"`{path_spec_string_from(p)}`",
                _fmt(c["valid"]),
                _fmt(t["delta_mean"]),
                _fmt(t["delta_mean_abs"]),
                _fmt(t["delta_max_abs"]),
                f"{_fmt(t['ratio_min'], '.6f')} to {_fmt(t['ratio_max'], '.6f')}",
                *[_fmt(t[f"frac_ratio_dev_gt_{e:g}"], ".4f") for e in thresholds],
            ]
        )
    lines.append(
        _md_table(
            [
                "Candidate",
                "Path",
                "Valid",
                "Mean delta",
                "Mean abs delta",
                "Max abs delta",
                "Ratio range",
                *[f"Frac abs(ratio-1) > {e:g}" for e in thresholds],
            ],
            tok_rows,
        )
    )
    lines += ["", "## 4. Sequence-level and distribution metrics", ""]
    seq_rows = []
    for c in results["comparisons"]:
        s, d = c["summary"]["sequence"], c["summary"]["distribution"]
        seq_rows.append(
            [
                f"`{c['candidate']}`",
                _fmt(s["delta_max_abs"]),
                f"{_fmt(s['ratio_min'], '.6f')} to {_fmt(s['ratio_max'], '.6f')}",
                f"{s['num_bitwise_equal']}/{s['num_sequences']}",
                _fmt(d["kl_mean"]),
                _fmt(d["kl_max"]),
                f"{d['greedy_flip_count']}/{d['num_positions']}",
                _fmt(d["logit_rel_l2"]),
            ]
        )
    lines.append(
        _md_table(
            [
                "Candidate",
                "Max abs seq delta",
                "Seq ratio range",
                "Bitwise-equal sequences",
                "Mean KL",
                "Max KL",
                "Greedy flips",
                "Logit rel L2",
            ],
            seq_rows,
        )
    )
    lines += [
        "",
        "## 5. Measured wall-clock time (this machine; not hardware cost)",
        "",
        _md_table(
            ["Path", "Device", "Seconds (one pass over all sequences)"],
            [
                [f"`{k}`", v["device"], _fmt(v["measured_wall_time_s"], ".3f")]
                for k, v in results["paths"].items()
            ],
        ),
        "",
        (
            "Emulated paths run the NumPy emulator on the host; their time is emulator time, not "
            "the speed of the emulated arithmetic."
        ),
        "",
    ]
    if figures:
        lines += (
            ["## 6. Figures", ""] + [f"![{f}](figures/{f})" for f in figures] + [""]
        )
    lines += [
        "## Limitations",
        "",
        "- Teacher-forced scoring of fixed sequences on one model; batch size 1, no padding.",
        (
            "- A greedy continuation is not a sampled RL rollout; sampled tokens with lower "
            "probability can be more sensitive."
        ),
        (
            "- Emulated paths replace decoder projections only (attention products, norms, "
            "embeddings and LM head run in the backend) and are software emulation."
        ),
        "- Results describe this backend, software stack and workload, not hardware in general.",
        "",
        "## Reproduce",
        "",
        "```bash",
        (
            f"systolic-drift reproduce experiment_{summary['experiment_id']} --diff"
            "  # run from the output root, or pass the full path"
        ),
        "```",
        "",
    ]
    return "\n".join(lines)


def path_spec_string_from(p: dict[str, Any]) -> str:
    chunk = p["prefill_chunk"]
    out = f"device={p['device']},dtype={p['dtype']},prefill={'full' if chunk is None else chunk}"
    return out + (f",emulate={p['emulate']}" if p["emulate"] else "")


def _make_figures(results: dict[str, Any], fig_dir: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig_dir.mkdir(parents=True, exist_ok=True)
    names = []
    comps = results["comparisons"]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for c in comps:
        lp = np.array([t["logp_ref"] for t in c["tokens"]])
        d = np.abs(np.array([t["delta_logp"] for t in c["tokens"]]))
        d = np.where(d == 0, np.nan, d)
        ax.scatter(lp, d, s=10, alpha=0.7, label=c["candidate"])
    ax.set_yscale("log")
    ax.set_xlabel("reference log-probability of the scored token")
    ax.set_ylabel("|delta logp| (zeros omitted)")
    ax.set_title("Per-token log-probability mismatch vs token probability")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / "delta_vs_logp.png", dpi=150)
    plt.close(fig)
    names.append("delta_vs_logp.png")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    labels, vals = [], []
    for c in comps:
        r = np.array([t["ratio"] for t in c["tokens"]])
        labels.append(c["candidate"])
        vals.append(np.abs(r - 1.0) + 1e-18)
    ax.boxplot(vals, tick_labels=labels, showfliers=True)
    ax.set_yscale("log")
    ax.set_ylabel("|ratio - 1| (+1e-18 for log scale)")
    ax.set_title("Implied per-token importance-ratio deviation")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right", fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / "ratio_deviation.png", dpi=150)
    plt.close(fig)
    names.append("ratio_deviation.png")
    return names


def write_artifacts(
    results: dict[str, Any],
    manifest: dict[str, Any],
    output_root: Path,
    exp_id: str,
    make_figures: bool = True,
) -> Path:
    """Write every artifact into ``output_root/experiment_<exp_id>/`` and return that path."""
    out_dir = Path(output_root) / f"experiment_{exp_id}"
    out_dir.mkdir(parents=True, exist_ok=False)
    summary = build_summary(results, exp_id)
    _write_json(out_dir / "manifest.json", {"experiment_id": exp_id, **manifest})
    _write_json(out_dir / "summary.json", summary)
    _write_csv(out_dir / "comparisons.csv", comparison_rows(results))
    _write_csv(
        out_dir / "token_metrics.csv",
        [
            {"candidate": c["candidate"], **t}
            for c in results["comparisons"]
            for t in c["tokens"]
        ],
    )
    _write_csv(
        out_dir / "sequence_metrics.csv",
        [
            {"candidate": c["candidate"], **s}
            for c in results["comparisons"]
            for s in c["sequences"]
        ],
    )
    figures = _make_figures(results, out_dir / "figures") if make_figures else []
    (out_dir / "report.md").write_text(
        render_report(results, manifest, summary, figures), encoding="utf-8"
    )
    return out_dir
