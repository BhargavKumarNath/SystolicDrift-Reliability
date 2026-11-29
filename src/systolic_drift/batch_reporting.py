"""Write v0.3 batch-invariance artifacts: manifest, summary, CSV/JSON metrics, figures, report.

Output layout::

    <output_root>/experiment_<id>/
    ├── manifest.json          # model, revision, versions, BLAS, threads, prompts, spec, seed
    ├── summary.json           # validity checks and per-dimension findings
    ├── contexts.csv           # one row per execution context: layout, determinism, wall time
    ├── comparisons.csv        # one row per (request, baseline context, candidate context)
    ├── attribution.csv        # one row per attributed (non-bitwise-equal) comparison
    ├── attribution.json       # non-invariant operations and per-layer residual deviation
    ├── kernel_probe.csv       # row-count invariance of selected row-wise modules
    ├── logits_metrics.json    # per-position metrics of non-equal comparisons, digests, revisit
    ├── figures/*.png
    └── report.md

Bitwise invariance, deviation magnitudes and measured wall-clock time are separate columns and
sections. This experiment does not use the simulator, so it reports no simulated cycles.
"""

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from systolic_drift.batch_invariance import DIMENSIONS
from systolic_drift.reporting import _fmt, _md_table, _write_csv, _write_json

_COMPARISON_FIELDS = (
    "comparison_id",
    "comparison",
    "dimension",
    "varied",
    "request_id",
    "prompt_id",
    "num_tokens",
    "baseline_context",
    "candidate_context",
    "candidate_slot",
    "candidate_batch_size",
    "interpretable",
    "run_to_run_floor_max_abs",
    "bitwise_equal",
    "positions_differing",
    "first_differing_position",
    "first_greedy_divergence_position",
    "num_positions",
    "logit_max_abs_error",
    "logit_rel_l2",
    "kl_mean",
    "kl_max",
    "greedy_flip_count",
    "greedy_flip_rate",
    "ref_margin_min",
    "ref_margin_at_flips_max",
    "non_finite_count",
)


def _comparison_row(c: dict[str, Any]) -> dict[str, Any]:
    row = {k: c.get(k) for k in _COMPARISON_FIELDS}
    for k, v in c.items():  # top-k columns are named after k
        if k.startswith("top") and "_overlap_" in k:
            row[k] = v
    return row


def _attribution_row(a: dict[str, Any]) -> dict[str, Any]:
    return {
        "comparison_id": a["comparison_id"],
        "dimension": a["dimension"],
        "varied": a["varied"],
        "trace_control_passed": a["trace_control_passed"],
        "first_source_op": a["first_source_op"],
        "first_source_kind": a["first_source_kind"],
        "first_affected_layer": a["first_affected_layer"],
        "num_sources": a["num_sources"],
        "source_kinds": json.dumps(a["source_kinds"], sort_keys=True),
        **{f"ops_{k}": v for k, v in a["counts"].items()},
    }


def _context_row(c: dict[str, Any]) -> dict[str, Any]:
    row = {
        k: v for k, v in c.items() if k not in ("logits_sha256", "measured_wall_s_all")
    }
    row["members"] = ";".join(c["members"])
    return row


def _group(
    rows: list[dict[str, Any]], *keys: str
) -> dict[tuple[Any, ...], list[dict[str, Any]]]:
    out: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in keys)].append(r)
    return out


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "comparisons": len(rows),
        "bitwise_equal": sum(r["bitwise_equal"] for r in rows),
        "positions_compared": sum(r["num_positions"] for r in rows),
        "positions_differing": sum(r["positions_differing"] for r in rows),
        "max_logit_abs_error": max(r["logit_max_abs_error"] for r in rows),
        "max_kl_mean": max(r["kl_mean"] for r in rows),
        "max_kl": max(r["kl_max"] for r in rows),
        "greedy_flips": sum(r["greedy_flip_count"] for r in rows),
        "all_interpretable": all(r["interpretable"] for r in rows),
    }


def _probe_summary(probe: list[dict[str, Any]]) -> dict[str, Any]:
    """Per module: row counts whose rows were not bitwise equal to the request-alone shape."""
    out: dict[str, Any] = {}
    for p in probe:
        m = out.setdefault(
            p["module"],
            {"module_type": p["module_type"], "reference_rows": p["reference_rows"],
             "row_counts_tested": [], "row_counts_not_bitwise_equal": [],
             "max_abs_diff": 0.0},
        )  # fmt: skip
        m["row_counts_tested"].append(p["rows"])
        if not p["bitwise_equal"]:
            m["row_counts_not_bitwise_equal"].append(p["rows"])
        m["max_abs_diff"] = max(m["max_abs_diff"], p["max_abs_diff"])
    return out


def build_summary(
    results: dict[str, Any], manifest: dict[str, Any], exp_id: str
) -> dict[str, Any]:
    comps = results["comparisons"]
    attrs = results["attributions"]
    status = results["attribution_status"]
    attr_by_id = {a["comparison_id"]: a for a in attrs}

    per_dimension: dict[str, Any] = {}
    for (dim, kind), rows in sorted(_group(comps, "dimension", "comparison").items()):
        agg = _aggregate(rows)
        kinds: dict[str, int] = defaultdict(int)
        for r in rows:
            a = attr_by_id.get(r["comparison_id"])
            if a is not None:
                kinds[a["first_source_kind"] or "none"] += 1
        agg["first_source_kind_counts"] = dict(sorted(kinds.items()))
        per_dimension.setdefault(dim, {})[kind] = agg

    per_varied = [
        {"dimension": d, "varied": v, "comparison": k, **_aggregate(rows)}
        for (d, v, k), rows in _group(
            comps, "dimension", "varied", "comparison"
        ).items()
    ]
    flips = [
        {
            "comparison_id": c["comparison_id"],
            "greedy_flip_count": c["greedy_flip_count"],
            "first_greedy_divergence_position": c["first_greedy_divergence_position"],
            "ref_margin_at_flips_max": c["ref_margin_at_flips_max"],
        }
        for c in comps
        if c["greedy_flip_count"]
    ]
    env = manifest["environment"]
    return {
        "experiment_id": exp_id,
        "experiment": "batch_invariance",
        "model_id": manifest["model"]["model_id"],
        "resolved_revision": manifest["model"]["resolved_revision"],
        "device": env["device"],
        "model_dtype": manifest["model"]["dtype"],
        "torch": env["torch"],
        "torch_num_threads": env["torch_num_threads"],
        "torch_blas": env.get("torch_blas"),
        "attn_implementation": manifest["model"]["attn_implementation"],
        "num_requests": len(results["requests"]),
        "num_contexts": len(results["context_runs"]),
        "num_comparisons": len(comps),
        "checks": {
            "all_contexts_run_to_run_deterministic": all(
                c["run_to_run_bitwise"] for c in results["context_runs"]
            ),
            "reference_revisit_bitwise": all(
                r["bitwise_equal"] for r in results["reference_revisit"]
            ),
            "all_trace_controls_passed": all(a["trace_control_passed"] for a in attrs),
            "attribution_complete": status["skipped_over_limit"] == 0,
        },
        "attribution_status": status,
        "per_dimension": per_dimension,
        "per_varied": per_varied,
        "greedy_flips": flips,
        "kernel_probe": _probe_summary(results.get("kernel_probe", [])),
    }


# --------------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------------

_DIMENSION_TEXT = {
    "batch_size": "Batch size B (equal-length requests, no padding or mask). Baseline: alone.",
    "order": "Slot order reversed (same members and B). Matched baseline: original order.",
    "padding": "Batch size 1 with an explicit all-ones mask, or padded by e tokens on one side.",
    "composition": "Different neighbours at fixed B, slot 0, padded length and side. Matched "
    "baseline: first neighbour set.",
    "prefill_chunk": "Batch size 1, KV-cache prefill in chunks of c tokens or one cached call.",
}


def _pass(flag: bool | None) -> str:
    return "n/a" if flag is None else ("**PASS**" if flag else "**FAIL**")


def render_report(
    results: dict[str, Any],
    manifest: dict[str, Any],
    summary: dict[str, Any],
    figure_names: list[str],
) -> str:
    env, model, wl = manifest["environment"], manifest["model"], manifest["workload"]
    checks = summary["checks"]
    status = summary["attribution_status"]
    out = [f"# SystolicDrift batch-invariance report: `{summary['experiment_id']}`", ""]

    out += ["## 1. Validity checks", ""]
    n_ctx = len(results["context_runs"])
    nondet = [
        c["context_id"] for c in results["context_runs"] if not c["run_to_run_bitwise"]
    ]
    out.append(
        f"- Run-to-run determinism ({manifest['spec']['repeats']} back-to-back executions per "
        f"context, tolerance 0): {_pass(checks['all_contexts_run_to_run_deterministic'])} "
        f"({n_ctx - len(nondet)}/{n_ctx} contexts bitwise deterministic)."
    )
    if nondet:
        out.append(
            f"  Non-deterministic contexts: {', '.join(nondet[:10])}. Their comparisons are "
            "flagged `interpretable=False`; differences there are bounded below by run-to-run "
            "variation and are not attributed to the varied dimension."
        )
    out.append(
        f"- Reference revisit (each request re-executed alone at the end): "
        f"{_pass(checks['reference_revisit_bitwise'])}."
    )
    out.append(
        f"- Trace control (traced logits bitwise equal to untraced logits): "
        f"{_pass(checks['all_trace_controls_passed'] if status['attributed'] else None)} "
        f"({status['attributed']} attributed comparisons, {status['trace_control_failures']} "
        f"failures, {status['skipped_over_limit']} skipped over the limit)."
    )
    out.append("")

    out += ["## 2. Setup", ""]
    out += [
        (
            f"- Model: `{model['model_id']}` revision `{model['resolved_revision']}`, "
            f"{model['dtype']}, attention `{model['attn_implementation']}`."
        ),
        (
            f"- Backend: `{env['device']}`, torch {env['torch']}, transformers "
            f"{env['transformers']}, BLAS `{env.get('torch_blas')}`, {env['torch_num_threads']} "
            f"threads, deterministic algorithms {env['deterministic_algorithms']}, "
            f"{env['platform']}."
        ),
        (
            f"- Workload: {len(wl['prompts'])} prompts, teacher-forced. Natural-length requests "
            f"({', '.join(str(p['num_tokens']) for p in wl['prompts'])} tokens) and the same "
            f"prompts truncated to {results['equal_len']} tokens for the equal-length batch-size "
            f"and order dimensions. Pad token id {results['pad_token_id']} (masked)."
        ),
        "- Reference: " + manifest["references"]["behavioural"] + ".",
        "",
        (
            "Terminology. *Run-to-run determinism*: repeating one context gives bitwise-identical "
            "logits. *Batch invariance*: a request's logits are bitwise identical when only batch "
            "size, slot or neighbours change. *Execution-path invariance*: bitwise identical under "
            "the declared execution change (padding, mask, chunked prefill, cache path). A "
            "difference is a *batch-dependent* or *execution-path-dependent numerical difference*, "
            "not random nondeterminism, when the contexts involved are themselves run-to-run "
            "deterministic."
        ),
        "",
    ]
    for d in DIMENSIONS:
        out.append(f"- `{d}`: {_DIMENSION_TEXT[d]}")
    out.append("")

    out += ["## 3. Invariance by dimension", ""]
    rows = []
    for r in sorted(summary["per_varied"], key=lambda r: (DIMENSIONS.index(r["dimension"]), r["comparison"], r["varied"])):  # fmt: skip
        rows.append(
            [
                r["dimension"],
                r["varied"],
                r["comparison"],
                f"{r['bitwise_equal']}/{r['comparisons']}",
                f"{r['positions_differing']}/{r['positions_compared']}",
                _fmt(r["max_logit_abs_error"]),
                _fmt(r["max_kl_mean"]),
                _fmt(r["max_kl"]),
                str(r["greedy_flips"]),
            ]
        )
    out.append(
        _md_table(
            ["dimension", "varied", "vs", "bitwise equal", "positions differing",
             "max abs logit diff", "max mean KL", "max KL", "greedy flips"],
            rows,
        )
    )  # fmt: skip
    out += [
        "",
        (
            "KL is `KL(P_baseline || P_candidate)` in nats from a float64 log-softmax. Logit "
            "differences are absolute (logit units)."
        ),
        "",
    ]

    out += ["## 4. Operation attribution", ""]
    out.append(
        "For every non-bitwise-equal comparison both executions were re-run with read-only "
        "hooks on every RMSNorm, projection, rotary embedding, final norm and `lm_head`. An "
        "operation is a *source* when its captured inputs are bitwise equal in both contexts "
        "but its output differs. Pseudo-operations (`attention_core` = RoPE + cache + masked "
        "SDPA, `mlp_act`, residual adds) are derived from neighbouring captures. The "
        "classification says which operation produced a context-dependent result on this "
        "backend; it does not establish why (kernel selection, reduction split or "
        "vectorisation are hypotheses)."
    )
    out.append("")
    arows = []
    for dim, kinds in summary["per_dimension"].items():
        for kind, agg in kinds.items():
            if agg["first_source_kind_counts"]:
                arows.append(
                    [dim, kind, ", ".join(f"`{k}` x{n}" for k, n in agg["first_source_kind_counts"].items())]
                )  # fmt: skip
    if arows:
        out.append(_md_table(["dimension", "vs", "first source operation kind"], arows))
        layers = [a["first_affected_layer"] for a in results["attributions"]]
        known = [x for x in layers if x is not None]
        if known:
            out += [
                "",
                (
                    f"First affected decoder layer: min {min(known)}, max {max(known)} over "
                    f"{len(known)} attributed comparisons."
                ),
            ]
    else:
        out.append("No comparison differed, so nothing was attributed.")
    out.append("")

    probe = summary.get("kernel_probe") or {}
    if probe:
        out += ["### Kernel probe: row-wise modules versus row count", ""]
        out.append(
            "Each module is applied to the real input rows of one request (captured from its "
            "batch-size-1 reference) as a `(1, M, K)` input. For `M` below the request length "
            "the first `M` rows are used; above it the rows are repeated cyclically. Rows are "
            "compared bitwise with the same rows computed at the request's own length. Only the "
            "row count changes, so a difference means the kernel's per-row result depends on "
            "the number of rows it is given."
        )
        out.append("")
        out.append(
            _md_table(
                ["module", "type", "request rows", "row counts tested",
                 "row counts not bitwise equal", "max abs diff"],
                [[f"`{name}`", m["module_type"], str(m["reference_rows"]),
                  ", ".join(map(str, m["row_counts_tested"])),
                  ", ".join(map(str, m["row_counts_not_bitwise_equal"])) or "none",
                  _fmt(m["max_abs_diff"])]
                 for name, m in probe.items()],
            )
        )  # fmt: skip
        out.append("")

    out += ["## 5. Token-level effects", ""]
    flips = summary["greedy_flips"]
    n = summary["num_comparisons"]
    if flips:
        out.append(
            _md_table(
                ["comparison", "flips", "first divergence position", "max ref margin at flips"],
                [[f"`{f['comparison_id']}`", str(f["greedy_flip_count"]),
                  str(f["first_greedy_divergence_position"]), _fmt(f["ref_margin_at_flips_max"])]
                 for f in flips],
            )
        )  # fmt: skip
    else:
        out.append(
            f"No greedy (argmax) flips in {n} comparisons. This is a valid negative result for "
            "this model, prompt set and backend only."
        )
    out.append("")

    out += ["## 6. Measured wall-clock time (separate from numerics)", ""]
    out.append(
        "Median of the repeated executions, measured on this machine with `time.perf_counter` "
        "(MPS is synchronised). Not simulated. This experiment does not use the SystolicDrift "
        "simulator, so there are no simulated cycles. Timings are indicative only (small "
        "workloads, no warm-up isolation)."
    )
    out.append("")
    trows = []
    for (dim, varied), ctxs in sorted(_group(results["context_runs"], "dimension", "varied").items()):  # fmt: skip
        wall = sum(c["measured_wall_s_median"] for c in ctxs)
        real = sum(c["real_tokens"] for c in ctxs)
        padded = sum(c["padded_tokens"] for c in ctxs)
        trows.append(
            [dim, varied, str(len(ctxs)), str(real), str(padded), f"{wall * 1e3:.1f}",
             f"{real / wall:.0f}" if wall > 0 else "n/a"]
        )  # fmt: skip
    out.append(
        _md_table(
            ["dimension", "varied", "contexts", "real tokens", "pad tokens",
             "sum of median wall [ms]", "real tokens / s"],
            trows,
        )
    )  # fmt: skip
    out.append("")

    if figure_names:
        out += ["## Figures", ""]
        out += [f"![{f}](figures/{f})" for f in figure_names]
        out.append("")

    out += ["## 7. Limitations", ""]
    out += [
        (
            f"- Measured on one backend (`{env['device']}`, {model['dtype']}) in one process. "
            "Bitwise results can change with the torch version, BLAS library, thread count, "
            "attention implementation or hardware; they are not a property of the model."
        ),
        (
            "- Teacher-forced only; no free-running generation. Chunked prefill is batch size 1; "
            "batched chunked prefill and decode-time batching are not tested."
        ),
        (
            "- Llama-family models only (explicit module paths). Results describe this prompt set "
            "and these sequence lengths."
        ),
        (
            "- Attribution localises the first context-dependent operation; it does not inspect "
            "kernels. Pseudo-operations group several tensor ops (e.g. RoPE + SDPA)."
        ),
        "- No NVIDIA, vLLM or multi-GPU behaviour is measured or emulated here.",
        "",
    ]
    out += ["## 8. Reproduction", ""]
    out.append(
        "Re-run with the configuration in `manifest.json` (model revision, prompt ids, token "
        "ids, spec, seed, thread count). `logits_metrics.json` holds the SHA-256 of every "
        "request's logits in every context for bitwise comparison across runs."
    )
    cmd = manifest["spec"].get("notes", {}).get("command")
    if cmd:
        out += ["", "```bash", cmd, "```"]
    out.append("")
    return "\n".join(out)


def _make_figures(results: dict[str, Any], fig_dir: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    comps = [c for c in results["comparisons"] if c["comparison"] == "vs_reference"]
    if not comps:
        return []
    fig_dir.mkdir(parents=True, exist_ok=True)
    names = []

    groups = sorted(
        _group(comps, "dimension", "varied").items(),
        key=lambda kv: (DIMENSIONS.index(kv[0][0]), kv[0][1]),
    )
    nonzero = [c["logit_max_abs_error"] for c in comps if c["logit_max_abs_error"] > 0]
    floor = (min(nonzero) / 10) if nonzero else 1e-9
    fig, ax = plt.subplots(figsize=(max(8, 0.55 * len(groups) + 3), 4.8))
    rng = np.random.default_rng(0)
    cmap = plt.get_cmap("tab10")
    for i, ((dim, _v), rows) in enumerate(groups):
        colour = cmap(DIMENSIONS.index(dim) % 10)
        ys = [c["logit_max_abs_error"] for c in rows]
        xs = i + rng.uniform(-0.18, 0.18, len(ys))
        eq = [y == 0 for y in ys]
        ax.scatter(
            xs[~np.array(eq)], [y for y in ys if y > 0], color=colour, s=18, alpha=0.8
        )
        ax.scatter(xs[np.array(eq)], [floor] * sum(eq), color=colour, marker="_", s=60)
    ax.axhline(floor, color="grey", lw=0.6, ls=":")
    ax.text(
        len(groups) - 0.5, floor, " bitwise equal", va="bottom", ha="right", fontsize=7
    )
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(
        [f"{d}\n{v}" for (d, v), _ in groups], rotation=60, fontsize=6, ha="right"
    )
    ax.set_yscale("log")
    ax.set_ylabel("max |logit difference| vs request alone")
    ax.set_title(
        "Per-request logit deviation by execution context (one point per request)"
    )
    ax.grid(True, which="both", axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "logit_deviation_by_context.png", dpi=150)
    plt.close(fig)
    names.append("logit_deviation_by_context.png")

    attrs = [a for a in results["attributions"] if a["trace_control_passed"]]
    if attrs:
        num_layers = results["num_layers"]
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for dim in DIMENSIONS:
            prof = [
                a["residual_max_abs_by_layer"] for a in attrs if a["dimension"] == dim
            ]
            if not prof:
                continue
            med = np.median(np.array(prof), axis=0)
            ax.plot(range(num_layers + 1), np.maximum(med, floor), marker=".",
                    label=f"{dim} (n={len(prof)})", color=cmap(DIMENSIONS.index(dim) % 10))  # fmt: skip
        ax.set_yscale("log")
        ax.set_xlabel(
            "residual stream entering layer i (i = num_layers: final norm input)"
        )
        ax.set_ylabel("median max |difference| vs baseline")
        ax.set_title(
            "Where context-dependent differences enter and grow (attributed comparisons)"
        )
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(fig_dir / "residual_deviation_by_layer.png", dpi=150)
        plt.close(fig)
        names.append("residual_deviation_by_layer.png")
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
    summary = build_summary(results, manifest, exp_id)
    _write_json(out_dir / "manifest.json", {"experiment_id": exp_id, **manifest})
    _write_json(out_dir / "summary.json", summary)
    _write_csv(
        out_dir / "contexts.csv", [_context_row(c) for c in results["context_runs"]]
    )
    _write_csv(
        out_dir / "comparisons.csv",
        [_comparison_row(c) for c in results["comparisons"]],
    )
    if results["attributions"]:
        _write_csv(
            out_dir / "attribution.csv",
            [_attribution_row(a) for a in results["attributions"]],
        )
    if results.get("kernel_probe"):
        _write_csv(out_dir / "kernel_probe.csv", results["kernel_probe"])
    _write_json(
        out_dir / "attribution.json",
        {"status": results["attribution_status"], "records": results["attributions"]},
    )
    _write_json(
        out_dir / "logits_metrics.json",
        {
            "kl_direction": "KL(P_baseline || P_candidate), nats, float64 log-softmax",
            "reference_revisit": results["reference_revisit"],
            "logits_sha256": {
                c["context_id"]: c["logits_sha256"] for c in results["context_runs"]
            },
            "requests": results["requests"],
            "contexts": results["contexts"],
            "per_position_non_equal": results["per_position"],
        },
    )
    figures = _make_figures(results, out_dir / "figures") if make_figures else []
    (out_dir / "report.md").write_text(
        render_report(results, manifest, summary, figures), encoding="utf-8"
    )
    return out_dir
