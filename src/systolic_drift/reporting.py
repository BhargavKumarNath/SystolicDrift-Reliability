"""Write v0.2 experiment artifacts: manifest, summary, CSV/JSON metrics, figures and report.

Output layout::

    <output_root>/experiment_<id>/
    ├── manifest.json             # reproducibility: model, revision, versions, prompts, spec
    ├── summary.json              # compact findings and validity checks
    ├── projection_metrics.csv    # one row per intervention: projection, logit, cost metrics
    ├── layer_propagation.csv     # hidden-state deviation after every decoder layer
    ├── logits_metrics.json       # per-prompt, per-position logit comparison (compact top-k)
    ├── figures/*.png
    └── report.md

Numerical error, simulated cycles and measured wall-clock time are kept in separate columns
and sections. Raw prompt text is only written if it was explicitly retained in the manifest.
"""

import csv
import json
import math
from pathlib import Path
from typing import Any

_ERROR_KINDS = (
    "injected_perturbation",
    "accumulation_error",
    "input_quantization_error",
    "simulated_vs_exact",
    "backend_vs_exact",
)


def _json_default(obj: Any) -> Any:
    if hasattr(obj, "item"):
        return obj.item()
    if isinstance(obj, tuple):
        return list(obj)
    raise TypeError(f"Not JSON serialisable: {type(obj).__name__}")


def _write_json(path: Path, payload: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=_json_default, allow_nan=True)
        f.write("\n")


def _ok_rows(results: dict[str, Any]) -> list[dict[str, Any]]:
    return [r for r in results["interventions"] if r["status"] == "ok"]


def _flatten_config(config: dict[str, Any], prefix: str = "cfg_") -> dict[str, Any]:
    """Flatten a (possibly nested) config dict; v0.2 ``SystolicConfig`` columns are unchanged."""
    flat: dict[str, Any] = {}
    for k, v in config.items():
        if isinstance(v, dict):
            flat.update(_flatten_config(v, f"{prefix}{k}_"))
        else:
            flat[f"{prefix}{k}"] = v
    return flat


def flatten_intervention(row: dict[str, Any]) -> dict[str, Any]:
    """One flat CSV row. Column prefixes: ``err_`` numerical error, ``sim_`` simulated cost,
    ``wall_`` measured wall-clock seconds."""
    flat: dict[str, Any] = {
        "intervention_id": row.get("intervention_id"),
        "status": row["status"],
        "layer_idx": row["layer_idx"],
        "projection": row["projection"],
        "module_name": row["module_name"],
        "config_label": row["config_label"],
        **_flatten_config(row["config"]),
    }
    if row["status"] != "ok":
        flat["skip_reason"] = row.get("skip_reason")
        return flat
    flat.update(
        {
            "shape_m": row["shape_m"],
            "shape_k": row["shape_k"],
            "shape_n": row["shape_n"],
            "act_rms": row["activation_profile"]["rms"],
            "act_max_abs": row["activation_profile"]["max_abs"],
            "act_crest_factor": row["activation_profile"]["crest_factor"],
        }
    )
    for kind in _ERROR_KINDS:
        for metric, value in row["projection_error"][kind].items():
            flat[f"err_{kind}_{metric}"] = value
    for k, v in row["logits"].items():
        flat[f"logit_{k}"] = v
    flat["propagation_ratio"] = row["propagation_ratio"]
    flat["upstream_unchanged"] = row["upstream_unchanged"]
    for k, v in row["simulated_cost"].items():
        if k not in ("tile_shape",):
            flat[f"sim_{k}"] = v
    for k, v in row["measured_wall_time_s"].items():
        flat[f"wall_{k}_s"] = v
    return flat


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames: list[str] = []
    for r in rows:
        for k in r:
            if k not in fieldnames:
                fieldnames.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_summary(
    results: dict[str, Any], manifest: dict[str, Any], exp_id: str
) -> dict[str, Any]:
    ok = _ok_rows(results)
    compact = [
        {
            "intervention_id": r["intervention_id"],
            "layer_idx": r["layer_idx"],
            "projection": r["projection"],
            "config_label": r["config_label"],
            "injected_rel_l2": r["projection_error"]["injected_perturbation"]["rel_l2"],
            "accumulation_rel_l2": r["projection_error"]["accumulation_error"][
                "rel_l2"
            ],
            "input_quantization_rel_l2": r["projection_error"][
                "input_quantization_error"
            ]["rel_l2"],
            "logit_rel_l2": r["logits"]["logit_rel_l2"],
            "kl_mean": r["logits"]["kl_mean"],
            "kl_max": r["logits"]["kl_max"],
            "greedy_flip_count": r["logits"]["greedy_flip_count"],
            "greedy_flip_rate": r["logits"]["greedy_flip_rate"],
            "propagation_ratio": r["propagation_ratio"],
            "simulated_total_cycles": r["simulated_cost"].get("total_cycles"),
        }
        for r in ok
    ]
    ranked = sorted(compact, key=lambda c: c["kl_mean"], reverse=True)
    repeat = results["intervention_repeat_check"]
    return {
        "experiment_id": exp_id,
        "model_id": manifest["model"]["model_id"],
        "resolved_revision": manifest["model"]["resolved_revision"],
        "device": manifest["environment"]["device"],
        "model_dtype": manifest["model"]["dtype"],
        "num_prompts": len(manifest["workload"]["prompts"]),
        "num_positions": sum(p["num_tokens"] for p in manifest["workload"]["prompts"]),
        "checks": {
            "baseline_deterministic": results["determinism_check"]["passed"],
            "all_controls_passed": all(c["passed"] for c in results["control_checks"]),
            "intervention_repeat_passed": None if repeat is None else repeat["passed"],
            "all_upstream_hidden_states_unchanged": all(
                r["upstream_unchanged"] for r in ok
            ),
        },
        "interventions_ok": len(ok),
        "interventions_skipped": len(results["interventions"]) - len(ok),
        "total_greedy_flips": int(sum(c["greedy_flip_count"] for c in compact)),
        "most_sensitive_by_kl_mean": [c["intervention_id"] for c in ranked[:5]],
        "interventions": compact,
    }


def _fmt(x: Any, spec: str = ".3e") -> str:
    if x is None:
        return "n/a"
    if isinstance(x, float):
        if math.isnan(x):
            return "nan"
        return format(x, spec)
    return str(x)


def _md_table(header: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join([" --- "] * len(header)) + "|",
    ]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def render_report(
    results: dict[str, Any],
    manifest: dict[str, Any],
    summary: dict[str, Any],
    figure_names: list[str],
) -> str:
    m, env, wl, spec = (
        manifest["model"],
        manifest["environment"],
        manifest["workload"],
        manifest["spec"],
    )
    ok = _ok_rows(results)
    k = spec["top_k"]
    checks = summary["checks"]
    out: list[str] = [
        f"# SystolicDrift model-impact report: `{summary['experiment_id']}`",
        "",
    ]

    out += ["## 1. Validity checks", ""]
    det = results["determinism_check"]
    out.append(
        f"- Baseline run-to-run determinism (same process, tolerance 0): "
        f"**{'PASS' if det['passed'] else 'FAIL'}** (max logit diff "
        f"{_fmt(det['logits_max_abs_diff'])}, max hidden diff {_fmt(det['hidden_max_abs_diff'])})."
    )
    out.append(
        f"- Baseline vs control (hook installed, original output replayed through the restore "
        f"path, tolerance {spec['control_atol']}): "
        f"**{'PASS' if checks['all_controls_passed'] else 'FAIL'}** for "
        f"{sum(c['passed'] for c in results['control_checks'])}/{len(results['control_checks'])} "
        "targets."
    )
    for c in results["control_checks"]:
        if not c["passed"]:
            out.append(
                f"  - `{c['module_name']}` FAILED: logit diff {_fmt(c['logits_max_abs_diff'])}, "
                f"replay exact {c['replay_bitwise_exact']}. Interventions there were skipped and "
                "nothing is attributed to SystolicDrift."
            )
    rep = results["intervention_repeat_check"]
    if rep is not None:
        out.append(
            f"- Intervention repeatability (`{rep['intervention_id']}`, prompt "
            f"`{rep['prompt_id']}`, tolerance 0): **{'PASS' if rep['passed'] else 'FAIL'}**."
        )
    out.append(
        "- Hidden states upstream of the intervened layer bitwise unchanged: "
        f"**{'PASS' if checks['all_upstream_hidden_states_unchanged'] else 'FAIL'}**."
    )
    out.append("")

    out += ["## 2. Setup", ""]
    out.append(
        f"- Model: `{m['model_id']}` (revision `{m['resolved_revision'] or m['requested_revision']}`), "
        f"`{m['model_type']}`, {m['num_hidden_layers']} layers, dtype `{m['dtype']}`, "
        f"attention `{m['attn_implementation']}`."
    )
    out.append(
        f"- Backend: `{env['device']}`, torch {env['torch']}, transformers {env['transformers']}, "
        f"numpy {env['numpy']}, Python {env['python']}, {env['platform']}, "
        f"{env['torch_num_threads']} threads, deterministic algorithms {env['deterministic_algorithms']}."
    )
    out.append(
        f"- Workload: {summary['num_prompts']} prompts, {summary['num_positions']} teacher-forced "
        f"positions, batch size 1, no padding, no KV cache, max_seq_len {wl['max_seq_len']}. "
        f"Prompt text stored: {wl['prompt_text_stored']} (ids and SHA-256 hashes in manifest)."
    )
    out.append(f"- Behavioural reference: {manifest['references']['behavioural']}.")
    out.append(
        f"- Projection-local reference: {manifest['references']['projection_local']}."
    )
    out.append("")
    out.append("SystolicDrift configurations (one projection replaced per run):")
    out.append("")
    out.append(
        _md_table(
            ["label", "operands", "accumulator", "reduction", "array", "purpose"],
            [
                [
                    f"`{c['label']}`",
                    c["summary"]["operands"],
                    c["summary"]["accumulator"],
                    c["summary"]["reduction"],
                    c["summary"]["array"],
                    c["description"],
                ]
                for c in spec["configs"]
            ],
        )
    )
    out.append("")

    out += ["## 3. Projection error and final-logit impact", ""]
    out.append(
        "`injected` = replacement vs original module output (what the model received). "
        "`accum` = simulator vs FP64 on identical quantised operands. `quant` = FP64 quantised "
        "vs FP64 unquantised. All are relative L2 over all evaluated rows. KL is "
        "KL(P_baseline || P_intervention) in nats per position. Ratio = logit rel L2 / injected "
        "rel L2 (descriptive, not a universal layer property). For the high-precision "
        "`fp32in_fp64acc_ws` injection the injected deviation is at the backend's own rounding "
        "level, so its ratio mainly reflects downstream FP32 re-rounding, not amplification."
    )
    out.append("")
    table = []
    for r in ok:
        pe, lg = r["projection_error"], r["logits"]
        table.append(
            [
                str(r["layer_idx"]),
                r["projection"],
                f"`{r['config_label']}`",
                _fmt(pe["injected_perturbation"]["rel_l2"]),
                _fmt(pe["accumulation_error"]["rel_l2"]),
                _fmt(pe["input_quantization_error"]["rel_l2"]),
                _fmt(lg["logit_rel_l2"]),
                _fmt(lg["kl_mean"]),
                _fmt(lg["kl_max"]),
                f"{lg['greedy_flip_count']}/{lg['num_positions']}",
                _fmt(lg[f"top{k}_overlap_mean"], ".4f"),
                _fmt(r["propagation_ratio"], ".3g"),
            ]
        )
    out.append(
        _md_table(
            [
                "layer",
                "proj",
                "config",
                "injected",
                "accum",
                "quant",
                "logit rel L2",
                "KL mean",
                "KL max",
                "flips",
                f"top-{k} overlap",
                "ratio",
            ],
            table,
        )
    )
    out.append("")
    backend = [r["projection_error"]["backend_vs_exact"]["rel_l2"] for r in ok]
    if backend:
        out.append(
            f"Baseline backend error at the intervened projections (original output vs FP64, "
            f"rel L2): {_fmt(min(backend))} to {_fmt(max(backend))}. Injected deviations of this "
            "order are at the backend's own rounding level."
        )
        out.append("")

    out += ["## 4. Token comparison", ""]
    flip_lines = []
    for d in results["per_prompt_details"]:
        for p in d["prompts"]:
            for pos in p["positions"]:
                if pos["greedy_flip"]:
                    flip_lines.append(
                        [
                            f"`{d['intervention_id']}`",
                            f"`{p['prompt_id']}`",
                            str(pos["position"]),
                            str(pos["ref_argmax"]),
                            str(pos["test_argmax"]),
                            _fmt(pos["ref_top1_margin"], ".4f"),
                            _fmt(pos["kl"]),
                        ]
                    )
    if flip_lines:
        out.append(
            f"{len(flip_lines)} greedy flips (token ids; reference top-1/top-2 logit margin at the "
            "flipped position):"
        )
        out.append("")
        out.append(
            _md_table(
                [
                    "intervention",
                    "prompt",
                    "pos",
                    "ref id",
                    "test id",
                    "ref margin",
                    "KL",
                ],
                flip_lines,
            )
        )
    else:
        out.append(
            "No greedy token flips occurred in any intervention on this workload. This is a valid "
            "negative result for these prompts and configurations only; it does not show that the "
            "configurations are safe in general. Distributional changes are in section 3."
        )
    margins = [r["logits"]["ref_margin_min"] for r in ok]
    if margins:
        out.append("")
        out.append(
            f"Smallest reference top-1/top-2 margin in the workload: {_fmt(min(margins), '.4f')}."
        )
    out.append("")

    out += ["## 5. Execution cost (kept separate)", ""]
    out.append(
        "Simulated cycles come from the SystolicDrift idealised array model (wavefront, preload, "
        "drain; no memory system), summed over the per-prompt matmuls; they exist only for "
        "systolic-array configurations (`n/a` otherwise). Accumulator models report analytical "
        "operation counts instead (promotions, alignment groups), in `projection_metrics.csv` "
        "`sim_*` columns. Measured wall-clock time "
        f"is on `{env['device']}` for this software stack and includes the Python emulator; it is "
        "not an estimate of accelerator latency. The two are not comparable quantities."
    )
    out.append("")
    out.append(
        _md_table(
            [
                "intervention",
                "simulated cycles",
                "simulated MACs",
                "measured baseline fwd (s)",
                "measured intervention fwd (s)",
                "measured emulator (s)",
            ],
            [
                [
                    f"`{r['intervention_id']}`",
                    _fmt(r["simulated_cost"].get("total_cycles")),
                    _fmt(r["simulated_cost"].get("num_macs")),
                    _fmt(r["measured_wall_time_s"]["baseline_forward_total"], ".3f"),
                    _fmt(
                        r["measured_wall_time_s"]["intervention_forward_total"], ".3f"
                    ),
                    _fmt(r["measured_wall_time_s"]["simulator_emulation_total"], ".3f"),
                ]
                for r in ok
            ],
        )
    )
    out.append("")

    if figure_names:
        out += ["## 6. Figures", ""]
        out += [f"![{n}](figures/{n})" for n in figure_names]
        out.append("")

    out += ["## 7. What was measured, emulated and not tested", ""]
    out += [
        f"- Measured: model forward passes on `{env['device']}` in `{m['dtype']}`; wall-clock times.",
        (
            "- Emulated: the replaced projection's matmul, computed by the SystolicDrift "
            "software simulator. This is not a measurement of any physical accelerator."
        ),
        (
            "- One projection is replaced per run. Every other operation, including all other "
            "matmuls, attention, normalisation and the LM head, runs in the baseline backend."
        ),
        "- Teacher-forced next-token logits only; no free-running generation.",
        "- Batch size 1 without padding; batch-size and batch-composition effects are not tested.",
        (
            "- Results describe this model, revision, prompt set and backend. A small prompt "
            "set cannot establish that a configuration is safe or unsafe in general."
        ),
        "- The propagation ratio is a descriptive ratio of relative errors for this workload.",
        "",
    ]

    out += ["## 8. Reproduction", ""]
    out.append(
        "Re-run with the configuration in `manifest.json` (model revision, prompt ids, spec, seed). "
        "`input_ids` are stored in the manifest, so the token sequences can be checked even when "
        "prompt text was not stored."
    )
    if "command" in spec.get("notes", {}):
        out += ["", "```bash", spec["notes"]["command"], "```"]
    out.append("")
    return "\n".join(out)


def _make_figures(results: dict[str, Any], fig_dir: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ok = _ok_rows(results)
    if not ok:
        return []
    fig_dir.mkdir(parents=True, exist_ok=True)
    names = []

    labels = sorted({r["config_label"] for r in ok})
    markers = "osD^vP*X"
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for i, label in enumerate(labels):
        rows = [r for r in ok if r["config_label"] == label]
        x = [r["projection_error"]["injected_perturbation"]["rel_l2"] for r in rows]
        axes[0].scatter(
            x,
            [r["logits"]["logit_rel_l2"] for r in rows],
            label=label,
            marker=markers[i % len(markers)],
            alpha=0.8,
        )
        axes[1].scatter(
            x,
            [max(r["logits"]["kl_mean"], 1e-30) for r in rows],
            label=label,
            marker=markers[i % len(markers)],
            alpha=0.8,
        )
    for ax, ylab in zip(
        axes, ("final logit rel L2", "mean KL(P_ref || P_test) [nats]"), strict=True
    ):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("injected projection rel L2 (replacement vs original output)")
        ax.set_ylabel(ylab)
        ax.grid(True, which="both", alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.suptitle(
        "Projection error vs final-logit impact (one projection replaced per point)"
    )
    fig.tight_layout()
    fig.savefig(fig_dir / "projection_vs_logit_error.png", dpi=150)
    plt.close(fig)
    names.append("projection_vs_logit_error.png")

    ncols = min(len(labels), 6)
    nrows = math.ceil(len(labels) / ncols)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(4.2 * ncols, 4 * nrows), sharey=True, squeeze=False
    )
    flat_axes = list(axes.ravel())
    for ax in flat_axes[len(labels) :]:
        ax.set_visible(False)
    targets = sorted({(r["layer_idx"], r["projection"]) for r in ok})
    cmap = plt.get_cmap("tab20")
    colour = {t: cmap(i % 20) for i, t in enumerate(targets)}
    for ax, label in zip(flat_axes, labels, strict=False):
        for r in (r for r in ok if r["config_label"] == label):
            pts = [
                (p["hidden_state_index"], p["rel_l2"])
                for p in r["hidden_state_propagation"]
                if p["rel_l2"] > 0
            ]
            if pts:
                xs, ys = zip(*pts, strict=True)
                ax.plot(
                    xs,
                    ys,
                    marker=".",
                    color=colour[(r["layer_idx"], r["projection"])],
                    label=f"L{r['layer_idx']} {r['projection']}",
                )
        ax.set_yscale("log")
        ax.set_title(label, fontsize=9)
        ax.set_xlabel("hidden state index (i = output of layer i-1)")
        ax.grid(True, which="both", alpha=0.3)
    for row in axes:
        row[0].set_ylabel("hidden-state rel L2 vs baseline")
    flat_axes[len(labels) - 1].legend(fontsize=6)
    fig.suptitle(
        "Propagation of a single-projection intervention through the residual stream"
    )
    fig.tight_layout()
    fig.savefig(fig_dir / "hidden_state_propagation.png", dpi=150)
    plt.close(fig)
    names.append("hidden_state_propagation.png")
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
        out_dir / "projection_metrics.csv",
        [flatten_intervention(r) for r in results["interventions"]],
    )
    _write_csv(
        out_dir / "layer_propagation.csv",
        [
            {
                "intervention_id": r["intervention_id"],
                "layer_idx": r["layer_idx"],
                "projection": r["projection"],
                "config_label": r["config_label"],
                **p,
            }
            for r in _ok_rows(results)
            for p in r["hidden_state_propagation"]
        ],
    )
    _write_json(
        out_dir / "logits_metrics.json",
        {
            "kl_direction": "KL(P_baseline || P_intervention), nats, float64 log-softmax",
            "determinism_check": results["determinism_check"],
            "control_checks": results["control_checks"],
            "intervention_repeat_check": results["intervention_repeat_check"],
            "reference_topk": results["reference_topk"],
            "aggregate": {r["intervention_id"]: r["logits"] for r in _ok_rows(results)},
            "per_prompt": results["per_prompt_details"],
        },
    )
    figures = _make_figures(results, out_dir / "figures") if make_figures else []
    (out_dir / "report.md").write_text(
        render_report(results, manifest, summary, figures), encoding="utf-8"
    )
    return out_dir
