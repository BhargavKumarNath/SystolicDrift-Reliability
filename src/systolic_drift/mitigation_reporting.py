"""Write v0.5 mitigation artifacts: manifest, summary, CSV/JSON metrics, figures and report.

Output layout::

    <output_root>/experiment_<id>/
    ├── manifest.json        # model, revision, versions, prompts (calibration, held-out), scope, spec
    ├── summary.json         # validity checks, frontiers, budget selections, noise floor
    ├── plans.csv            # one row per (plan, prompt set): logit metrics, cost_*, err_*, wall_*
    ├── selections.csv       # cheapest evaluated plan per (family, budget), held-out outcome
    ├── sensitivity.csv      # single-unit profiling and ranking per selective-sweep base config
    ├── unit_metrics.csv     # per-unit local error and cost for every calibration plan
    ├── plans.json           # full nested plan rows (including overridden unit lists)
    ├── figures/*.png
    └── report.md

Column prefixes keep the three kinds of quantity apart: ``logit_`` / ``err_`` numerical error,
``cost_`` analytical arithmetic cost (exact counts, never cycles or time), ``wall_`` measured
wall-clock seconds on this machine (NumPy emulator and model forward; not hardware cost).
"""

import math
from pathlib import Path
from typing import Any

from systolic_drift.mitigation import COST_AXES
from systolic_drift.reporting import _fmt, _md_table, _write_csv, _write_json

_ERR_COMPARISONS = ("accumulation", "quantization", "injected")
_KIND_ORDER = ("noise_floor", "uniform", "selective", "reverse_control")


def flatten_plan(row: dict[str, Any], results: dict[str, Any]) -> dict[str, Any]:
    flat: dict[str, Any] = {
        k: row[k]
        for k in (
            "plan_id",
            "prompt_set",
            "family",
            "kind",
            "sweep",
            "k",
            "base_config",
            "upgrade_config",
            "units_in_scope",
            "units_overridden",
            "overridden_units_digest",
            "upstream_unchanged",
        )
    }
    for k, v in row["logits"].items():
        flat[f"logit_{k}"] = v
    for k, v in row["cost"].items():
        flat[f"cost_{k}"] = v
    for comp in _ERR_COMPARISONS:
        for scope in ("", "_overridden", "_base"):
            stats = row["local_error"][f"{comp}{scope}"]
            for stat in ("median", "max"):
                flat[f"err_{comp}{scope}_rel_l2_{stat}"] = stats[stat]
    for k, v in row["measured_wall_time_s"].items():
        flat[f"wall_{k}_s"] = v
    frontiers = results["frontiers"].get(row["family"], {})
    for axis in COST_AXES:
        if axis in frontiers:
            flat[f"on_frontier_{axis}"] = (
                row["plan_id"] in frontiers[axis]
                if row["prompt_set"] == "calibration"
                else None
            )
    picks = [
        s["budget"]
        for s in results["selections"]
        if s["plan_id"] == row["plan_id"] and s["family"] == row["family"]
    ]
    flat["selected_for_budgets"] = "|".join(picks) if picks else ""
    return flat


def _sensitivity_rows(results: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {"family": fam, "base_config": base, **r}
        for fam, by_base in results["sensitivity"].items()
        for base, rows in by_base.items()
        for r in rows
    ]


def _calibration(results: dict[str, Any]) -> list[dict[str, Any]]:
    return [p for p in results["plans"] if p["prompt_set"] == "calibration"]


def _floor_kl(results: dict[str, Any], prompt_set: str) -> float | None:
    for p in results["plans"]:
        if p["kind"] == "noise_floor" and p["prompt_set"] == prompt_set:
            return p["logits"]["kl_mean"]
    return None


def build_summary(
    results: dict[str, Any], manifest: dict[str, Any], exp_id: str
) -> dict[str, Any]:
    cal = _calibration(results)
    rep = results["repeat_check"]
    det_h = results["holdout_determinism_check"]
    return {
        "experiment_id": exp_id,
        "model_id": manifest["model"]["model_id"],
        "resolved_revision": manifest["model"]["resolved_revision"],
        "device": manifest["environment"]["device"],
        "model_dtype": manifest["model"]["dtype"],
        "scope_units": manifest["scope"]["num_units"],
        "full_decoder_coverage": manifest["scope"]["full_decoder_coverage"],
        "num_calibration_prompts": len(manifest["workload"]["calibration_prompts"]),
        "num_holdout_prompts": len(manifest["workload"]["holdout_prompts"]),
        "checks": {
            "baseline_deterministic": results["determinism_check"]["passed"],
            "holdout_baseline_deterministic": None
            if det_h is None
            else det_h["passed"],
            "plan_control_passed": results["control_check"]["passed"],
            "plan_repeat_passed": None if rep is None else rep["passed"],
            "all_upstream_hidden_states_unchanged": all(
                p["upstream_unchanged"] for p in results["plans"]
            ),
            "all_profiles_upstream_unchanged": all(
                r["upstream_unchanged"] for r in _sensitivity_rows(results)
            ),
        },
        "plans_calibration": len(cal),
        "plans_holdout": len(results["plans"]) - len(cal),
        "skipped": results["skipped"],
        "noise_floor_kl_mean": {
            "calibration": _floor_kl(results, "calibration"),
            "holdout": _floor_kl(results, "holdout"),
        },
        "frontiers": results["frontiers"],
        "selections": results["selections"],
        "plans": [
            {
                "plan_id": p["plan_id"],
                "prompt_set": p["prompt_set"],
                "kind": p["kind"],
                "kl_mean": p["logits"]["kl_mean"],
                "greedy_flip_count": p["logits"]["greedy_flip_count"],
                **{a: p["cost"][a] for a in COST_AXES},
            }
            for p in results["plans"]
        ],
    }


# --------------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------------


def _pass(x: Any) -> str:
    return "n/a" if x is None else ("**PASS**" if x else "**FAIL**")


def render_report(
    results: dict[str, Any],
    manifest: dict[str, Any],
    summary: dict[str, Any],
    figure_names: list[str],
) -> str:
    m, env, wl, sc = (
        manifest["model"],
        manifest["environment"],
        manifest["workload"],
        manifest["scope"],
    )
    ck = summary["checks"]
    out = [f"# SystolicDrift mitigation report: `{summary['experiment_id']}`", ""]
    out += [
        (
            "Selective precision, reduction schedules and weight formats compared on accuracy "
            "against analytical arithmetic cost. Every emulated result is software emulation on "
            f"`{env['device']}`; nothing here is a hardware measurement."
        ),
        "",
        "## 1. Validity checks",
        "",
        f"- Baseline run-to-run determinism, calibration (tolerance 0): {_pass(ck['baseline_deterministic'])}.",
        f"- Baseline run-to-run determinism, held-out (tolerance 0): {_pass(ck['holdout_baseline_deterministic'])}.",
        (
            f"- Plan control (all {results['control_check']['num_units']} scope projections hooked "
            f"at once, original outputs replayed; bitwise vs baseline): {_pass(ck['plan_control_passed'])}."
        ),
        f"- Plan repeatability (first plan re-run with fresh hooks, tolerance 0): {_pass(ck['plan_repeat_passed'])}.",
        (
            "- Hidden states before the first emulated layer bitwise unchanged in every plan and "
            f"profile: {_pass(ck['all_upstream_hidden_states_unchanged'] and ck['all_profiles_upstream_unchanged'])}."
        ),
        "",
    ]
    if results["skipped"]:
        out += [f"Skipped: {s}" for s in results["skipped"]] + [""]

    out += ["## 2. Setup", ""]
    out.append(
        f"- Model: `{m['model_id']}` (revision `{m['resolved_revision'] or m['requested_revision']}`), "
        f"{m['num_hidden_layers']} layers, dtype `{m['dtype']}`, attention `{m['attn_implementation']}`."
    )
    out.append(
        f"- Backend: `{env['device']}`, torch {env['torch']}, transformers {env['transformers']}, "
        f"numpy {env['numpy']}, Python {env['python']}, {env['platform']}, "
        f"{env['torch_num_threads']} threads, deterministic algorithms {env['deterministic_algorithms']}."
    )
    ncal = sum(p["num_tokens"] for p in wl["calibration_prompts"])
    nhold = sum(p["num_tokens"] for p in wl["holdout_prompts"])
    out.append(
        f"- Calibration: {len(wl['calibration_prompts'])} prompts, {ncal} teacher-forced "
        f"positions. Held-out: {len(wl['holdout_prompts'])} prompts, {nhold} positions "
        f"(no shared prompt id or text hash; dropped as overlapping: "
        f"{results['holdout_prompts_dropped_as_overlapping'] or 'none'}). Batch size 1, no "
        f"padding, no KV cache, max_seq_len {wl['max_seq_len']}."
    )
    out.append(
        f"- Scope: {sc['num_units']} of {sc['total_decoder_projections']} decoder projections "
        f"replaced in every plan ({'full decoder coverage' if sc['full_decoder_coverage'] else 'PARTIAL coverage: the other decoder projections run natively'}). "
        f"Not emulated: {sc['not_emulated']}."
    )
    out.append(f"- Behavioural reference: {manifest['references']['behavioural']}.")
    out.append(
        "- Error budgets (declared before the run): "
        + "; ".join(
            f"`{b['label']}` mean KL <= {b['max_kl_mean']:g}, flip rate <= {b['max_flip_rate']:g}"
            for b in manifest["spec"]["budgets"]
        )
        + "."
    )
    floor = summary["noise_floor_kl_mean"]
    out.append(
        f"- Emulation noise floor (`fp32_fp64acc` in every scope projection): mean KL "
        f"{_fmt(floor['calibration'])} calibration, {_fmt(floor['holdout'])} held-out. Plans "
        "near this value are indistinguishable from the baseline backend."
    )
    out.append("")

    out += [
        "## 3. Cost model (analytical, not cycles or time)",
        "",
        (
            "`acc add bits/MAC`: every accumulator addition weighted by the significand width it is "
            "performed in (BF16 8, FP32 24, FP64 53, Hopper-inspired inner adds 14, each FP32 "
            "promotion 24), divided by MACs. `state bits/output`: accumulator register bits per "
            "output in a streaming realisation (Kahan and chunked reduction hold two registers). "
            "`weight bits/param`: weight storage including block and tensor scales. These are "
            "first-order proxies (systolic_drift.cost); a frontier on them identifies "
            "configurations worth validating, not hardware-optimal ones."
        ),
        "",
    ]

    sec = 4
    cal = _calibration(results)
    families = manifest["spec"]["families"]
    for fam in families:
        name, axes = fam["name"], fam["cost_axes"]
        rows = [p for p in cal if p["family"] == name]
        if not rows:
            continue
        primary = axes[0]
        frontier = set(results["frontiers"][name][primary])
        rows.sort(key=lambda p: (p["cost"][primary], p["logits"]["kl_mean"]))
        out += [f"## {sec}. Family `{name}`", "", fam["description"], ""]
        table = []
        for p in rows:
            lg, le = p["logits"], p["local_error"]
            table.append(
                [
                    ("**F** " if p["plan_id"] in frontier else "")
                    + f"`{p['plan_id'].split('.', 1)[1]}`",
                    p["kind"],
                    *[_fmt(p["cost"][a], ".3f") for a in axes],
                    _fmt(p["cost"]["overridden_mac_fraction"], ".3f"),
                    _fmt(le["accumulation"]["median"]),
                    _fmt(le["quantization"]["median"]),
                    _fmt(lg["logit_rel_l2"]),
                    _fmt(lg["kl_mean"]),
                    _fmt(lg["kl_max"]),
                    f"{lg['greedy_flip_count']}/{lg['num_positions']}",
                ]
            )
        out.append(
            "Calibration prompts. **F** = on the (primary cost, mean KL) Pareto frontier. "
            "`accum` / `quant` are medians over units of local relative L2 error."
        )
        out.append("")
        out.append(
            _md_table(
                [
                    "plan",
                    "kind",
                    *[a.replace("_", " ") for a in axes],
                    "upgraded MAC frac",
                    "accum (med)",
                    "quant (med)",
                    "logit rel L2",
                    "KL mean",
                    "KL max",
                    "flips",
                ],
                table,
            )
        )
        out.append("")
        for axis in axes[1:]:
            out.append(
                f"Frontier on `{axis}` instead: "
                + ", ".join(
                    f"`{x.split('.', 1)[1]}`" for x in results["frontiers"][name][axis]
                )
                + "."
            )
            out.append("")
        # Ranking control: most vs least sensitive at equal k.
        pairs = []
        by_id = {p["plan_id"]: p for p in rows}
        for s in fam["sweeps"]:
            for k in s["reverse_ks"]:
                most = by_id.get(f"{name}.selective.{s['label']}.most{k}")
                least = by_id.get(f"{name}.reverse.{s['label']}.least{k}")
                if most and least:
                    pairs.append(
                        [
                            f"`{s['label']}`",
                            str(k),
                            _fmt(most["cost"][primary], ".3f"),
                            _fmt(least["cost"][primary], ".3f"),
                            _fmt(most["logits"]["kl_mean"]),
                            _fmt(least["logits"]["kl_mean"]),
                            f"{most['logits']['greedy_flip_count']} / {least['logits']['greedy_flip_count']}",
                        ]
                    )
        if pairs:
            out.append(
                "Ranking control: the k most sensitive units upgraded vs the k least sensitive."
            )
            out.append("")
            out.append(
                _md_table(
                    [
                        "sweep",
                        "k",
                        "cost (most)",
                        "cost (least)",
                        "KL mean (most)",
                        "KL mean (least)",
                        "flips most / least",
                    ],
                    pairs,
                )
            )
            out.append("")
        sens = results["sensitivity"].get(name, {})
        for base, srows in sens.items():
            top = srows[:5]
            out.append(
                f"Most sensitive units for `{base}` (single-unit mean KL): "
                + ", ".join(f"`{r['unit']}` {_fmt(r['kl_mean'])}" for r in top)
                + "."
            )
            out.append("")
        sec += 1

    out += [f"## {sec}. Budget selections and held-out validation", ""]
    sel_rows = []
    for s in results["selections"]:
        sel_rows.append(
            [
                s["family"],
                s["budget"],
                "none satisfies"
                if s["plan_id"] is None
                else f"`{s['plan_id'].split('.', 1)[1]}`",
                _fmt(s.get("cost"), ".3f"),
                _fmt(s.get("kl_mean")),
                _fmt(s.get("greedy_flip_rate"), ".4f"),
                _fmt(s.get("holdout_kl_mean")),
                _fmt(s.get("holdout_greedy_flip_rate"), ".4f"),
                {True: "yes", False: "**no**", None: "n/a"}[s.get("holdout_satisfied")],
            ]
        )
    out.append(
        "Cheapest *evaluated* plan meeting each budget on the calibration prompts (primary "
        "cost axis of the family), then re-run on the held-out prompts. Not a global optimum."
    )
    out.append("")
    out.append(
        _md_table(
            [
                "family",
                "budget",
                "selected plan",
                "cost",
                "KL mean (cal)",
                "flip rate (cal)",
                "KL mean (held-out)",
                "flip rate (held-out)",
                "held-out meets budget",
            ],
            sel_rows,
        )
    )
    out.append("")
    sec += 1

    out += [f"## {sec}. Measured wall-clock time (kept separate)", ""]
    out.append(
        f"Measured on `{env['device']}`. `emulator` is the NumPy emulation of every scope "
        "projection; `forward` is the hooked model forward pass, which contains the emulator time. No strategy "
        "here executes natively on this machine, so these numbers describe the research tool, "
        "not the cost of the strategy on hardware. They are not gated in CI."
    )
    out.append("")
    out.append(
        _md_table(
            ["plan", "prompt set", "emulator (s)", "forward (s)", "plan total (s)"],
            [
                [
                    f"`{p['plan_id']}`",
                    p["prompt_set"],
                    _fmt(p["measured_wall_time_s"]["emulator_total"], ".2f"),
                    _fmt(p["measured_wall_time_s"]["forward_total"], ".2f"),
                    _fmt(p["measured_wall_time_s"]["plan_total"], ".2f"),
                ]
                for p in results["plans"]
            ],
        )
    )
    out.append("")
    sec += 1

    if figure_names:
        out += [f"## {sec}. Figures", ""] + [
            f"![{n}](figures/{n})" for n in figure_names
        ]
        out.append("")
        sec += 1

    out += [
        f"## {sec}. What was measured, emulated and not tested",
        "",
        f"- Measured: model forward passes on `{env['device']}` in `{m['dtype']}`; wall-clock times.",
        (
            "- Emulated: every scope projection's matmul under the plan's operand format and "
            "accumulator (software emulation of published rules; not hardware)."
        ),
        (
            "- Analytical: all `cost_*` quantities. No simulated cycles are reported: the idealised "
            "systolic cycle model does not depend on accumulator precision and the vectorised "
            "accumulator models have no cycle model."
        ),
        (
            "- Not emulated: attention score and value products, softmax, norms, embeddings and the "
            "LM head run in the baseline backend."
        ),
        (
            "- Teacher-forced next-token logits only. A small prompt set cannot show that a plan is "
            "safe in general; the held-out check tests only that the selection transfers to these "
            "other prompts."
        ),
        (
            "- Sensitivity ranking is single-unit; interactions between units are captured only by "
            "evaluating the resulting plans end to end."
        ),
        "",
        f"## {sec + 1}. Reproduction",
        "",
        (
            "Re-run with the configuration in `manifest.json` (model revision, prompt ids, scope, "
            "families, budgets, seed)."
        ),
    ]
    cmd = manifest["spec"]["notes"].get("command")
    if cmd:
        out += ["", "```bash", cmd, "```"]
    out.append("")
    return "\n".join(out)


# --------------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------------

_KIND_STYLE = {
    "uniform": ("o", "C0"),
    "selective": ("s", "C1"),
    "reverse_control": ("x", "C3"),
}


def _make_figures(
    results: dict[str, Any], manifest: dict[str, Any], fig_dir: Path
) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cal = _calibration(results)
    if not cal:
        return []
    fig_dir.mkdir(parents=True, exist_ok=True)
    names: list[str] = []
    floor = _floor_kl(results, "calibration")

    for fam in manifest["spec"]["families"]:
        name, primary = fam["name"], fam["cost_axes"][0]
        rows = [p for p in cal if p["family"] == name]
        if not rows:
            continue
        frontier = set(results["frontiers"][name][primary])
        fig, ax = plt.subplots(figsize=(7.5, 5))
        for kind, (marker, colour) in _KIND_STYLE.items():
            pts = [p for p in rows if p["kind"] == kind]
            if pts:
                ax.scatter(
                    [p["cost"][primary] for p in pts],
                    [max(p["logits"]["kl_mean"], 1e-30) for p in pts],
                    marker=marker,
                    color=colour,
                    label=kind.replace("_", " "),
                    zorder=3,
                )
        front = sorted(
            (p for p in rows if p["plan_id"] in frontier),
            key=lambda p: p["cost"][primary],
        )
        ax.plot(
            [p["cost"][primary] for p in front],
            [max(p["logits"]["kl_mean"], 1e-30) for p in front],
            "k--",
            lw=1,
            label="Pareto frontier",
            zorder=2,
        )
        for p in rows:
            if p["kind"] == "uniform":
                ax.annotate(
                    p["base_config"],
                    (p["cost"][primary], max(p["logits"]["kl_mean"], 1e-30)),
                    fontsize=7,
                    xytext=(4, 4),
                    textcoords="offset points",
                )
        if floor:
            ax.axhline(
                floor, color="grey", lw=0.8, ls=":", label="emulation noise floor"
            )
        for b in manifest["spec"]["budgets"]:
            ax.axhline(b["max_kl_mean"], color="C2", lw=0.6, alpha=0.6)
            ax.text(
                ax.get_xlim()[1],
                b["max_kl_mean"],
                f" {b['label']}",
                fontsize=7,
                color="C2",
                va="center",
            )
        ax.set_yscale("log")
        ax.set_xlabel(f"{primary.replace('_', ' ')} (analytical)")
        ax.set_ylabel("mean KL(P_ref || P_plan) [nats], calibration")
        ax.set_title(f"{name}: accuracy vs analytical cost")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7, loc="best")
        fig.tight_layout()
        fname = f"pareto_{name}.png"
        fig.savefig(fig_dir / fname, dpi=150)
        plt.close(fig)
        names.append(fname)

        sweeps = [s for s in fam["sweeps"] if s["ks"]]
        if sweeps:
            fig, ax = plt.subplots(figsize=(7.5, 4.5))
            for i, s in enumerate(sweeps):
                for kind, ls, tag in (
                    ("selective", "-", "most"),
                    ("reverse_control", ":", "least"),
                ):
                    pts = sorted(
                        (
                            p
                            for p in rows
                            if p["kind"] == kind and p["sweep"] == s["label"]
                        ),
                        key=lambda p: p["k"],
                    )
                    if pts:
                        ax.plot(
                            [p["k"] for p in pts],
                            [max(p["logits"]["kl_mean"], 1e-30) for p in pts],
                            ls,
                            marker="o",
                            color=f"C{i}",
                            label=f"{s['label']} ({tag} sensitive first)",
                        )
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_xlabel("number of upgraded projections k")
            ax.set_ylabel("mean KL [nats], calibration")
            ax.set_title(f"{name}: selective upgrade sweep")
            ax.grid(True, which="both", alpha=0.3)
            ax.legend(fontsize=7)
            fig.tight_layout()
            fname = f"selective_sweep_{name}.png"
            fig.savefig(fig_dir / fname, dpi=150)
            plt.close(fig)
            names.append(fname)

    import numpy as np

    for fam_name, by_base in results["sensitivity"].items():
        for base, srows in by_base.items():
            layers = sorted({r["layer_idx"] for r in srows})
            projs = []
            for r in sorted(srows, key=lambda r: r["projection_order"]):
                if r["projection"] not in projs:
                    projs.append(r["projection"])
            grid = np.full((len(projs), len(layers)), np.nan)
            for r in srows:
                v = r["kl_mean"]
                grid[projs.index(r["projection"]), layers.index(r["layer_idx"])] = (
                    math.log10(v) if v and v > 0 else np.nan
                )
            fig, ax = plt.subplots(figsize=(max(6, 0.32 * len(layers) + 2), 3.6))
            im = ax.imshow(grid, aspect="auto", cmap="viridis")
            ax.set_yticks(range(len(projs)), projs, fontsize=8)
            ax.set_xticks(range(len(layers)), [str(x) for x in layers], fontsize=7)
            ax.set_xlabel("decoder layer")
            ax.set_title(
                f"Single-projection sensitivity, {base} (log10 mean KL)", fontsize=10
            )
            fig.colorbar(im, ax=ax)
            fig.tight_layout()
            fname = f"sensitivity_{fam_name}_{base}.png"
            fig.savefig(fig_dir / fname, dpi=150)
            plt.close(fig)
            names.append(fname)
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
    plans = sorted(
        results["plans"],
        key=lambda p: (p["prompt_set"], p["family"], _KIND_ORDER.index(p["kind"])),
    )
    if plans:
        _write_csv(out_dir / "plans.csv", [flatten_plan(p, results) for p in plans])
    if results["selections"]:
        _write_csv(out_dir / "selections.csv", results["selections"])
    sens = _sensitivity_rows(results)
    if sens:
        _write_csv(out_dir / "sensitivity.csv", sens)
    if results["unit_metrics"]:
        _write_csv(out_dir / "unit_metrics.csv", results["unit_metrics"])
    _write_json(
        out_dir / "plans.json",
        {
            "kl_direction": "KL(P_baseline || P_plan), nats, float64 log-softmax",
            "determinism_check": results["determinism_check"],
            "holdout_determinism_check": results["holdout_determinism_check"],
            "control_check": results["control_check"],
            "repeat_check": results["repeat_check"],
            "dropped_ks": results["dropped_ks"],
            "plans": results["plans"],
        },
    )
    figures = (
        _make_figures(results, manifest, out_dir / "figures") if make_figures else []
    )
    (out_dir / "report.md").write_text(
        render_report(results, manifest, summary, figures), encoding="utf-8"
    )
    return out_dir
