"""Regenerate the README showcase figures in ``figures/`` from committed canonical results.

Every figure is computed from a committed result directory (no hand-entered numbers), so it can
be reproduced and audited::

    uv run python scripts/make_showcase_figures.py
    uv run python scripts/make_showcase_figures.py --v05 results/mitigation/experiment_<id>

The v0.1 charts (``drift_by_precision_and_dataflow.png`` and siblings) come from
``scripts/make_charts.py`` and are not touched here. All values are software emulation or
measurements on the reference Apple M1; none is a hardware validation.
"""

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
V02 = REPO / "results/model_impact/experiment_20261128T150446Z_cd7dfd45"
V03_CPU = REPO / "results/batch_invariance/experiment_20261128T234128Z_0e3dd5d7"
V03_MPS = REPO / "results/batch_invariance/experiment_20261128T234653Z_8c001952"
V04_IMPACT = REPO / "results/arithmetic_impact/experiment_20261129T004835Z_27af3df5"
V04_STUDY = REPO / "results/arithmetic_study/experiment_20261129T002720Z_202f47d1"
V10_CONFORMANCE = REPO / "results/conformance/experiment_20261129T111645Z_fe110df5"
V10_BENCH = REPO / "results/benchmarks/core_m1.json"
V10_REPRO = REPO / "results/benchmarks/v1_0_reproduction.json"

# Validated categorical order (dataviz reference palette, light mode); used in fixed order.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SEQ_CMAP = "Blues"


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": INK_2,
            "axes.labelcolor": INK,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.fontsize": 8,
            "legend.frameon": False,
            "lines.linewidth": 2,
            "lines.markersize": 6,
            "font.size": 9,
        }
    )


def _rows(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _f(x: str) -> float:
    return float(x) if x not in ("", "None") else math.nan


def _save(fig: Any, out: Path, name: str, note: str, written: list[str]) -> None:
    fig.text(0.005, 0.005, note, fontsize=6.5, color=INK_2, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out / name, dpi=160)
    plt.close(fig)
    written.append(name)


# --------------------------------------------------------------------------------------------
# v0.2
# --------------------------------------------------------------------------------------------


def v02(out: Path, written: list[str]) -> None:
    rows = [r for r in _rows(V02 / "projection_metrics.csv") if r["status"] == "ok"]
    note = (
        f"Source: results/model_impact/{V02.name}; SmolLM2-135M, CPU FP32, 80 positions"
    )

    fig, ax = plt.subplots(figsize=(7, 4.6))
    for i, layer in enumerate(("0", "15", "29")):
        pts = [r for r in rows if r["layer_idx"] == layer]
        ax.scatter(
            [_f(r["err_injected_perturbation_rel_l2"]) for r in pts],
            [max(_f(r["logit_kl_mean"]), 1e-16) for r in pts],
            s=36,
            color=SERIES[i],
            edgecolor=SURFACE,
            linewidth=1,
            label=f"layer {layer}",
            zorder=3,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("injected projection error (rel L2 vs original output)")
    ax.set_ylabel("mean KL(P_baseline || P_intervention) [nats]")
    ax.set_title("v0.2: a local projection error and its model-level impact")
    ax.legend(title="intervened layer", loc="upper left")
    _save(fig, out, "v02_injected_error_vs_kl.png", note, written)

    cfg = "bf16in_bf16acc_os_seq"
    sel = sorted(
        (r for r in rows if r["config_label"] == cfg),
        key=lambda r: _f(r["propagation_ratio"]),
    )
    fig, ax = plt.subplots(figsize=(7, 4.4))
    labels = [f"L{r['layer_idx']} {r['projection']}" for r in sel]
    vals = [_f(r["propagation_ratio"]) for r in sel]
    ax.barh(labels, vals, color=SERIES[0], height=0.6)
    ax.axvline(1.0, color=INK_2, lw=1, ls="--")
    ax.text(
        1.02, -0.6, "ratio 1: error neither grows nor shrinks", fontsize=7, color=INK_2
    )
    for y, v in enumerate(vals):
        ax.text(v, y, f" {v:.2f}", va="center", fontsize=7, color=INK)
    ax.set_xlabel("propagation ratio = final-logit rel L2 / injected rel L2")
    ax.set_title("v0.2: which projections amplify a BF16-accumulation error")
    ax.grid(axis="y", visible=False)
    _save(fig, out, "v02_propagation_ratio.png", note, written)

    prop = _rows(V02 / "layer_propagation.csv")
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for i, layer in enumerate(("0", "15", "29")):
        pts = sorted(
            (
                p
                for p in prop
                if p["config_label"] == cfg
                and p["projection"] == "down_proj"
                and p["layer_idx"] == layer
                and _f(p["rel_l2"]) > 0
            ),
            key=lambda p: int(p["hidden_state_index"]),
        )
        ax.plot(
            [int(p["hidden_state_index"]) for p in pts],
            [_f(p["rel_l2"]) for p in pts],
            marker="o",
            markersize=4,
            color=SERIES[i],
            label=f"down_proj replaced at layer {layer}",
        )
    ax.set_yscale("log")
    ax.set_xlabel(
        "hidden state index (i = output of decoder layer i - 1; 30 = final norm)"
    )
    ax.set_ylabel("hidden-state rel L2 vs baseline")
    ax.set_title(
        "v0.2: one replaced projection, propagated through the residual stream"
    )
    ax.legend()
    _save(fig, out, "v02_residual_propagation.png", note, written)


# --------------------------------------------------------------------------------------------
# v0.3
# --------------------------------------------------------------------------------------------


def v03(out: Path, written: list[str]) -> None:
    backends = (("CPU", V03_CPU), ("MPS", V03_MPS))
    data = {name: _rows(d / "comparisons.csv") for name, d in backends}
    dims = ["batch_size", "composition", "order", "padding", "prefill_chunk"]
    note = (
        f"Source: results/batch_invariance/{V03_CPU.name[11:]} (CPU), "
        f"{V03_MPS.name[11:]} (MPS); SmolLM2-135M FP32, Apple M1"
    )

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    width = 0.38
    for i, (name, rows) in enumerate(data.items()):
        fr = []
        for d in dims:
            sub = [r for r in rows if r["dimension"] == d]
            fr.append(100 * sum(r["bitwise_equal"] == "True" for r in sub) / len(sub))
        xs = [j + (i - 0.5) * width for j in range(len(dims))]
        ax.bar(xs, fr, width=width - 0.04, color=SERIES[i], label=name)
        for x, v in zip(xs, fr, strict=True):
            ax.text(x, v + 1.5, f"{v:.0f}%", ha="center", fontsize=7, color=INK)
    ax.set_xticks(range(len(dims)), [d.replace("_", " ") for d in dims])
    ax.set_ylim(0, 112)
    ax.set_ylabel("comparisons bitwise equal to the request alone [%]")
    ax.set_title(
        "v0.3: which execution changes alter the logits depends on the backend"
    )
    ax.legend(title="backend")
    ax.grid(axis="x", visible=False)
    _save(fig, out, "v03_bitwise_invariance_by_dimension.png", note, written)

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for i, (name, rows) in enumerate(data.items()):
        for j, d in enumerate(dims):
            vals = [
                _f(r["logit_max_abs_error"])
                for r in rows
                if r["dimension"] == d and r["bitwise_equal"] != "True"
            ]
            xs = [j + (i - 0.5) * 0.36 + 0.02 * ((k % 7) - 3) for k in range(len(vals))]
            ax.scatter(
                xs,
                vals,
                s=14,
                color=SERIES[i],
                alpha=0.8,
                label=name if j == 0 else None,
                edgecolor="none",
            )
    ax.set_yscale("log")
    ax.set_xticks(range(len(dims)), [d.replace("_", " ") for d in dims])
    ax.set_ylabel("max |logit difference| (non-equal comparisons only)")
    ax.set_title("v0.3: size of batch-dependent logit differences (0 greedy flips)")
    ax.legend(title="backend")
    ax.grid(axis="x", visible=False)
    _save(fig, out, "v03_logit_deviation_by_dimension.png", note, written)

    attr = _rows(V03_CPU / "attribution.csv")
    kinds = sorted({a["first_source_kind"] for a in attr})
    fig, ax = plt.subplots(figsize=(7, 3.8))
    width = 0.8 / max(1, len(kinds))
    for i, kind in enumerate(kinds):
        counts = [
            sum(a["dimension"] == d and a["first_source_kind"] == kind for a in attr)
            for d in dims
        ]
        xs = [j + (i - (len(kinds) - 1) / 2) * width for j in range(len(dims))]
        ax.bar(xs, counts, width=width - 0.04, color=SERIES[i], label=kind)
    ax.set_xticks(range(len(dims)), [d.replace("_", " ") for d in dims])
    for j, d in enumerate(dims):
        if not any(a["dimension"] == d for a in attr):
            ax.text(j, 0.6, "all bitwise\nequal", ha="center", fontsize=7, color=INK_2)
    ax.set_ylabel("attributed comparisons")
    ax.set_title(
        "v0.3: first operation whose output changes with the batch context (CPU)"
    )
    ax.legend(title="first source operation")
    ax.grid(axis="x", visible=False)
    _save(
        fig,
        out,
        "v03_first_source_operation.png",
        f"Source: results/batch_invariance/{V03_CPU.name[11:]} (CPU); SmolLM2-135M FP32, Apple M1",
        written,
    )


# --------------------------------------------------------------------------------------------
# v0.4
# --------------------------------------------------------------------------------------------


def v04(out: Path, written: list[str]) -> None:
    study = _rows(V04_STUDY / "study.csv")
    snote = f"Source: results/arithmetic_study/{V04_STUDY.name}; seeded NumPy study, software emulation"

    s1 = [
        r for r in study if r["study"] == "S1_hopper_nc" and r["accumulator"] != "fp64"
    ]
    order = ["16", "32", "64", "128", "256", ""]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for i, k in enumerate(("256", "1024", "4096")):
        pts = {
            r["promotion_interval"]: _f(r["accum_rel_l2"]) for r in s1 if r["k"] == k
        }
        ax.plot(
            range(len(order)),
            [pts[o] for o in order],
            marker="o",
            color=SERIES[i],
            label=f"K = {k}",
        )
    ax.set_xticks(range(len(order)), [o or "none" for o in order])
    ax.set_yscale("log")
    ax.set_xlabel("FP32 promotion interval N_C (products)")
    ax.set_ylabel("accumulation error (rel L2 vs FP64, same operands)")
    ax.set_title("v0.4: Hopper-inspired 14-bit accumulation, paper-derived emulator")
    ax.legend()
    _save(fig, out, "v04_hopper_promotion_interval.png", snote, written)

    s2 = [
        r
        for r in study
        if r["study"] == "S2_block_scaling" and r["outlier_factor"] == "100.0"
    ]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for i, fmt in enumerate(("mxfp4", "nvfp4", "mxfp8_e4m3")):
        pts = sorted(
            (
                (int(r["block_size"]), _f(r["operand_a_rel_l2_non_outlier"]))
                for r in s2
                if r["format"] == fmt and r["block_size"]
            ),
        )
        ax.plot(
            [p[0] for p in pts],
            [p[1] for p in pts],
            marker="o",
            color=SERIES[i],
            label=fmt,
        )
    ax.set_xscale("log", base=2)
    ax.set_xticks([16, 32, 64], ["16", "32", "64"])
    ax.set_yscale("log")
    ax.set_xlabel(
        "block size along K (32 = OCP MX, 16 = NVFP4; others are research variants)"
    )
    ax.set_ylabel("activation error on non-outlier channels (rel L2)")
    ax.set_title("v0.4: 100x outlier channels poison shared 4-bit blocks")
    ax.legend()
    _save(fig, out, "v04_block_size_vs_outliers.png", snote, written)

    s3 = [
        r
        for r in study
        if r["study"] == "S3_reduction"
        and r["outlier_factor"] == "1.0"
        and r["accumulator"] == "bf16_sequential"
    ]
    chunks = ["8", "16", "32", "64", "128", ""]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for i, fmt in enumerate(("bf16", "mxfp8_e4m3", "mxfp4")):
        pts = {r["chunk_size"]: _f(r["accum_rel_l2"]) for r in s3 if r["format"] == fmt}
        ax.plot(
            range(len(chunks)),
            [pts.get(c, math.nan) for c in chunks],
            marker="o",
            color=SERIES[i],
            label=f"{fmt} operands",
        )
    ax.set_xticks(range(len(chunks)), [c or "full K" for c in chunks])
    ax.set_yscale("log")
    ax.set_xlabel("BF16 partial-reduction chunk size (K = 1024)")
    ax.set_ylabel("accumulation error (rel L2)")
    ax.set_title(
        "v0.4: fixed-size partial reductions cut BF16 accumulation error 3x to 5x"
    )
    ax.legend()
    _save(fig, out, "v04_reduction_chunk_size.png", snote, written)

    imp = [
        r for r in _rows(V04_IMPACT / "projection_metrics.csv") if r["status"] == "ok"
    ]
    inote = (
        f"Source: results/arithmetic_impact/{V04_IMPACT.name}; SmolLM2-135M, CPU FP32"
    )
    fmts = [
        ("bf16_fp64acc", "BF16"),
        ("fp8t_fp64acc", "FP8 E4M3 per-tensor"),
        ("fp8e4m3_fp64acc", "FP8 E4M3 unscaled"),
        ("mxfp8e4m3_fp64acc", "MXFP8 E4M3"),
        ("nvfp4_fp64acc", "NVFP4 1D"),
        ("nvfp4w2d_fp64acc", "NVFP4 16x16 weights"),
        ("mxfp4_fp64acc", "MXFP4"),
    ]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    med = [
        statistics.median(
            _f(r["err_injected_perturbation_rel_l2"])
            for r in imp
            if r["config_label"] == c
        )
        for c, _ in fmts
    ]
    flips = [
        sum(int(r["logit_greedy_flip_count"]) for r in imp if r["config_label"] == c)
        for c, _ in fmts
    ]
    ys = range(len(fmts))
    ax.hlines(list(ys), 0, med, color=GRID, lw=2)
    ax.scatter(med, list(ys), s=64, color=SERIES[0], zorder=3)
    for y, v, fl in zip(ys, med, flips, strict=True):
        ax.text(
            v, y, f"  {v:.1e}  ({fl} flips / 480)", va="center", fontsize=7, color=INK
        )
    ax.set_yticks(list(ys), [n for _, n in fmts])
    ax.set_xscale("log")
    ax.set_xlim(min(med) / 2, max(med) * 30)
    ax.invert_yaxis()
    ax.set_xlabel("median injected projection error (rel L2, FP64 accumulation)")
    ax.set_title("v0.4: operand-format error ladder at model level")
    ax.grid(axis="y", visible=False)
    _save(fig, out, "v04_format_error_ladder.png", inote, written)

    mits = [
        ("bf16_bf16acc_seq_rne", "BF16 sequential (RNE)"),
        ("bf16_bf16acc_seq_sr", "BF16 stochastic rounding"),
        ("bf16_bf16acc_chunk16_rne", "BF16 16-element chunks"),
        ("bf16_bf16acc_seq_kahan", "BF16 + Kahan"),
        ("bf16_fp32acc_seq_rne", "FP32 accumulator"),
    ]
    targets = sorted({(int(r["layer_idx"]), r["projection"]) for r in imp})
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    offsets = [(i - (len(mits) - 1) / 2) * 0.13 for i in range(len(mits))]
    for i, (cfg, name) in enumerate(mits):
        vals = []
        for layer, proj in targets:
            r = next(
                r
                for r in imp
                if r["config_label"] == cfg
                and int(r["layer_idx"]) == layer
                and r["projection"] == proj
            )
            vals.append(max(_f(r["logit_kl_mean"]), 1e-12))
        ax.scatter(
            [j + offsets[i] for j in range(len(targets))],
            vals,
            s=40,
            color=SERIES[i],
            edgecolor=SURFACE,
            linewidth=1,
            label=name,
            zorder=3,
        )
    ax.set_yscale("log")
    ax.set_xticks(range(len(targets)), [f"L{layer} {p}" for layer, p in targets])
    ax.set_ylabel("mean KL vs baseline [nats]")
    ax.set_title("v0.4: BF16 accumulation mitigations, one projection replaced")
    ax.legend(ncol=2, fontsize=7)
    ax.grid(axis="x", visible=False)
    _save(fig, out, "v04_mitigations_model_level.png", inote, written)


# --------------------------------------------------------------------------------------------
# v0.5
# --------------------------------------------------------------------------------------------

_SWEEP_NAMES = {
    "bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne": "BF16 sequential base, top-k to FP32 acc",
    "bf16_bf16acc_chunk16_rne+bf16_fp32acc_seq_rne": "BF16 chunk-16 base, top-k to FP32 acc",
    "fp8t_hopper_ncinf+fp8t_hopper_nc128": "FP8 no promotion, top-k promoted every 128",
    "a16_wmxfp4_fp64acc+a16_wmxfp8_fp64acc": "MXFP4 weights, top-k to MXFP8",
}
_KINDS = (("uniform", "o"), ("selective", "s"), ("reverse_control", "X"))


def v05(out: Path, written: list[str], d: Path) -> None:
    plans = _rows(d / "plans.csv")
    manifest = json.loads((d / "manifest.json").read_text())
    budgets = manifest["spec"]["budgets"]
    note = (
        f"Source: results/mitigation/{d.name}; SmolLM2-135M CPU FP32, all 210 projections "
        "emulated; analytical cost"
    )
    cal = [p for p in plans if p["prompt_set"] == "calibration"]
    floor = next(
        (_f(p["logit_kl_mean"]) for p in cal if p["kind"] == "noise_floor"), None
    )
    titles = {
        "bf16-accumulation": "BF16 operands: accumulator choice and selective FP32",
        "fp8-promotion": "FP8 operands: Hopper-inspired promotion interval",
        "weight-format": "Weight-only formats: MXFP4 base, selective MXFP8",
    }
    for fam in manifest["spec"]["families"]:
        name, axis = fam["name"], fam["cost_axes"][0]
        rows = [p for p in cal if p["family"] == name]
        if not rows:
            continue
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        for i, (kind, marker) in enumerate(_KINDS):
            pts = [p for p in rows if p["kind"] == kind]
            if pts:
                ax.scatter(
                    [_f(p[f"cost_{axis}"]) for p in pts],
                    [_f(p["logit_kl_mean"]) for p in pts],
                    marker=marker,
                    s=48,
                    color=SERIES[i],
                    edgecolor=SURFACE,
                    linewidth=1,
                    label=kind.replace("_", " "),
                    zorder=3,
                )
        front = sorted(
            (p for p in rows if p.get(f"on_frontier_{axis}") == "True"),
            key=lambda p: _f(p[f"cost_{axis}"]),
        )
        ax.plot(
            [_f(p[f"cost_{axis}"]) for p in front],
            [_f(p["logit_kl_mean"]) for p in front],
            color=INK,
            lw=1,
            ls="--",
            label="Pareto frontier",
            zorder=2,
        )
        uni = sorted(
            (p for p in rows if p["kind"] == "uniform"),
            key=lambda p: _f(p[f"cost_{axis}"]),
        )
        for j, p in enumerate(uni):
            ax.annotate(
                p["base_config"],
                (_f(p[f"cost_{axis}"]), _f(p["logit_kl_mean"])),
                fontsize=6.5,
                color=INK_2,
                xytext=(6, (4, -12, 16)[j % 3] if name == "fp8-promotion" else 4),
                textcoords="offset points",
            )
        for b in budgets:
            ax.axhline(b["max_kl_mean"], color=INK_2, lw=0.7, ls=":")
            ax.annotate(
                f"{b['label']} budget",
                (1.0, b["max_kl_mean"]),
                xycoords=("axes fraction", "data"),
                fontsize=6.5,
                color=INK_2,
                ha="right",
                va="bottom",
            )
        kls = [_f(p["logit_kl_mean"]) for p in rows]
        ax.set_yscale("log")
        ax.set_ylim(
            min(min(kls), min(b["max_kl_mean"] for b in budgets)) / 3, max(kls) * 3
        )
        if floor:
            ax.text(
                0.99,
                0.02,
                f"emulation noise floor (FP32 operands, FP64 accumulation): {floor:.1e}, "
                "below this axis",
                transform=ax.transAxes,
                fontsize=6.5,
                color=INK_2,
                ha="right",
            )
        if name in ("bf16-accumulation", "fp8-promotion"):
            ax.set_xscale("log", base=2)
            ticks = (
                [8, 12, 16, 24, 32, 53]
                if name == "bf16-accumulation"
                else [14, 16, 24, 53]
            )
            ax.set_xticks(ticks, [str(t) for t in ticks])
            ax.minorticks_off()
        ax.set_xlabel(f"{axis.replace('_', ' ')} (analytical)")
        ax.set_ylabel("mean KL vs baseline [nats], calibration prompts")
        ax.set_title(f"v0.5: {titles.get(name, name)}")
        ax.legend(loc="lower left" if name == "bf16-accumulation" else "center right")
        _save(fig, out, f"v05_pareto_{name.replace('-', '_')}.png", note, written)

    # Ranking control: most vs least sensitive upgraded at equal k.
    pairs = []
    for p in cal:
        if p["kind"] == "reverse_control":
            most_id = (
                p["plan_id"]
                .replace(".reverse.", ".selective.")
                .replace(f".least{p['k']}", f".most{p['k']}")
            )
            most = next((q for q in cal if q["plan_id"] == most_id), None)
            if most:
                pairs.append((f"{p['family']}\nk = {p['k']}", most, p))
    if pairs:
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        xs = range(len(pairs))
        for x, (_, m, lst) in zip(xs, pairs, strict=True):
            ax.plot(
                [x, x],
                [_f(m["logit_kl_mean"]), _f(lst["logit_kl_mean"])],
                color=GRID,
                lw=2,
                zorder=1,
            )
        ax.scatter(
            list(xs),
            [_f(m["logit_kl_mean"]) for _, m, _ in pairs],
            s=56,
            color=SERIES[0],
            label="k most sensitive upgraded",
            zorder=3,
        )
        ax.scatter(
            list(xs),
            [_f(lst["logit_kl_mean"]) for _, _, lst in pairs],
            s=56,
            marker="X",
            color=SERIES[1],
            label="k least sensitive upgraded (control)",
            zorder=3,
        )
        ax.set_yscale("log")
        ax.set_xticks(list(xs), [lab for lab, _, _ in pairs], fontsize=7)
        ax.set_xlim(-0.6, len(pairs) - 0.4)
        ax.set_ylabel("mean KL vs baseline [nats]")
        ax.set_title(
            "v0.5: does the sensitivity ranking matter? (same number of upgrades)"
        )
        ax.legend()
        ax.grid(axis="x", visible=False)
        _save(fig, out, "v05_ranking_control.png", note, written)

    sens = _rows(d / "sensitivity.csv")
    base = "bf16_bf16acc_seq_rne"
    srows = [r for r in sens if r["base_config"] == base]
    if srows:
        layers = sorted({int(r["layer_idx"]) for r in srows})
        projs: list[str] = []
        for r in sorted(srows, key=lambda r: int(r["projection_order"])):
            if r["projection"] not in projs:
                projs.append(r["projection"])
        grid = [[math.nan] * len(layers) for _ in projs]
        for r in srows:
            v = _f(r["kl_mean"])
            grid[projs.index(r["projection"])][layers.index(int(r["layer_idx"]))] = (
                math.log10(v) if v > 0 else math.nan
            )
        fig, ax = plt.subplots(figsize=(9, 3.4))
        im = ax.imshow(grid, aspect="auto", cmap=SEQ_CMAP)
        ax.set_yticks(range(len(projs)), projs)
        ax.set_xticks(range(len(layers)), [str(x) for x in layers], fontsize=7)
        ax.set_xlabel("decoder layer")
        ax.grid(False)
        ax.set_title(
            "v0.5: single-projection sensitivity to BF16 accumulation (log10 mean KL)"
        )
        cb = fig.colorbar(im, ax=ax, pad=0.01)
        cb.ax.tick_params(labelsize=7)
        cb.set_label("log10 mean KL (replaced alone)", fontsize=7)
        _save(fig, out, "v05_sensitivity_heatmap.png", note, written)

    hold = {p["plan_id"]: p for p in plans if p["prompt_set"] == "holdout"}
    matched = [
        (p, hold[p["plan_id"]])
        for p in cal
        if p["plan_id"] in hold and p["kind"] != "noise_floor"
    ]
    if matched:
        fams = list(dict.fromkeys(p["family"] for p, _ in matched))
        fig, ax = plt.subplots(figsize=(7, 5.4))
        for i, fam in enumerate(fams[:3]):
            pts = [(c, h) for c, h in matched if c["family"] == fam]
            ax.scatter(
                [_f(c["logit_kl_mean"]) for c, _ in pts],
                [_f(h["logit_kl_mean"]) for _, h in pts],
                s=40,
                color=SERIES[i],
                edgecolor=SURFACE,
                linewidth=1,
                label=fam,
                zorder=3,
            )
        vals = [_f(c["logit_kl_mean"]) for c, _ in matched] + [
            _f(h["logit_kl_mean"]) for _, h in matched
        ]
        lo, hi = min(v for v in vals if v > 0) / 2, max(vals) * 2
        ax.plot(
            [lo, hi],
            [lo, hi],
            color=INK_2,
            lw=1,
            ls="--",
            label="held-out = calibration",
        )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel("mean KL, calibration prompts")
        ax.set_ylabel("mean KL, held-out prompts")
        ax.set_title("v0.5: do selected plans transfer to unseen prompts?")
        ax.legend(loc="upper left")
        _save(fig, out, "v05_holdout_transfer.png", note, written)

    by_k: dict[str, list[tuple[int, float, float]]] = defaultdict(list)
    for p in cal:
        if p["kind"] == "selective":
            by_k[_SWEEP_NAMES.get(p["sweep"], p["sweep"])].append(
                (
                    int(p["k"]),
                    _f(p["cost_overridden_mac_fraction"]),
                    _f(p["logit_kl_mean"]),
                )
            )
    if by_k:
        fig, ax = plt.subplots(figsize=(7.5, 4.4))
        for i, (lab, pts) in enumerate(list(by_k.items())[:4]):
            pts.sort()
            ax.plot(
                [100 * f for _, f, _ in pts],
                [kl for _, _, kl in pts],
                marker="o",
                color=SERIES[i],
                label=lab,
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("share of MACs in upgraded projections [%]")
        ax.set_ylabel("mean KL vs baseline [nats]")
        ax.set_title(
            "v0.5: accuracy vs share of the model upgraded (top-k by sensitivity)"
        )
        ax.legend(fontsize=7)
        _save(fig, out, "v05_selective_upgrade_curve.png", note, written)


# --------------------------------------------------------------------------------------------
# v1.0
# --------------------------------------------------------------------------------------------


def v10(out: Path, written: list[str]) -> None:
    # Per-token |delta logp| distribution per execution path (log scale).
    tokens = _rows(V10_CONFORMANCE / "token_metrics.csv")
    comps = _rows(V10_CONFORMANCE / "comparisons.csv")
    order = sorted(
        (c["candidate"] for c in comps),
        key=lambda c: statistics.median(
            abs(_f(t["delta_logp"])) for t in tokens if t["candidate"] == c
        ),
    )
    kind = {
        c["candidate"]: (
            2
            if c["emulate"] not in ("", "None")
            else 1
            if c["dtype"] != "float32"
            else 0
        )
        for c in comps
    }
    kind_names = (
        "FP32, different execution path (KV-cache decode, chunked prefill, MPS)",
        "reduced-precision model dtype (BF16 / FP16 weights and activations)",
        "SystolicDrift emulation on every decoder projection",
    )
    floor = 1e-12
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    for i, c in enumerate(order):
        vals = sorted(
            max(abs(_f(t["delta_logp"])), floor) for t in tokens if t["candidate"] == c
        )
        col = SERIES[kind[c]]
        ax.scatter(vals, [i] * len(vals), s=7, alpha=0.25, color=col, linewidths=0)
        ax.plot([statistics.median(vals)], [i], marker="|", markersize=14, color=INK)
        ax.plot([vals[-1]], [i], marker="o", markersize=4, color=col)
    for k, name in enumerate(kind_names):
        ax.scatter([], [], color=SERIES[k], label=name, s=14)
    ax.axvline(math.log(1.2), color=INK_2, linestyle="--", linewidth=1)
    ax.text(
        math.log(1.2),
        -0.6,
        " ratio 1.2\n (PPO clip)",
        fontsize=7,
        color=INK_2,
        va="bottom",
    )
    ax.set_xscale("log")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order, fontsize=8)
    ax.set_xlabel(
        "per-token |logp_ref - logp_candidate| [nats] (bar: median, dot: max)"
    )
    ax.set_title("v1.0: per-token log-prob mismatch vs CPU FP32 full forward")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.13), fontsize=7)
    n_tok = len([t for t in tokens if t["candidate"] == order[0]])
    note = (
        f"SmolLM2-135M, {n_tok} teacher-forced tokens, identical weights, every path bitwise "
        "run-to-run deterministic; M1, measured; emulation is software.\n"
        f"Source: {V10_CONFORMANCE.relative_to(REPO)}"
    )
    _save(fig, out, "v10_conformance_logprob_mismatch.png", note, written)

    # Measured speedups: kernels (cycle vs vectorised engine) and whole experiments.
    bench = json.loads(V10_BENCH.read_text())
    repro = json.loads(V10_REPRO.read_text())
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.4, 4.0))
    kern = defaultdict(dict)
    for c in bench["cases"]:
        if c["kernel"].startswith("systolic"):
            df = "WS" if "weight" in c["kernel"] else "OS"
            kern[f"{df} {c['shape']}"][c["engine"]] = c["median_ms"]
    labels = list(kern)
    y = range(len(labels))
    a1.barh([i + 0.2 for i in y], [kern[k]["cycle"] for k in labels], height=0.4,
            color=SERIES[1], label="cycle-stepped (reference)")  # fmt: skip
    a1.barh([i - 0.2 for i in y], [kern[k]["vectorized"] for k in labels], height=0.4,
            color=SERIES[0], label="vectorised (default)")  # fmt: skip
    for i, k in enumerate(labels):
        a1.text(kern[k]["cycle"], i + 0.2, f" {kern[k]['cycle'] / kern[k]['vectorized']:.0f}x",
                va="center", fontsize=7, color=INK)  # fmt: skip
    a1.set_xscale("log")
    a1.set_yticks(list(y))
    a1.set_yticklabels(labels)
    a1.set_xlabel("median ms per matmul (16x16 array, BF16)")
    a1.set_xlim(right=max(v["cycle"] for v in kern.values()) * 3)
    a1.set_title("Systolic engine (bitwise-identical output)")
    a1.legend(fontsize=7, loc="lower right")
    exps = repro["experiments"]
    names = [e["experiment"] for e in exps]
    ye = range(len(names))
    a2.barh([i + 0.2 for i in ye], [e["wall_time_s_v0x"] for e in exps], height=0.4,
            color=SERIES[1], label="v0.x (committed manifest)")  # fmt: skip
    a2.barh([i - 0.2 for i in ye], [e["wall_time_s_v1_0"] for e in exps], height=0.4,
            color=SERIES[0], label="v1.0 re-run")  # fmt: skip
    for i, e in enumerate(exps):
        tag = "identical" if e["identical"] else "DIFFERENT"
        a2.text(e["wall_time_s_v0x"], i + 0.2,
                f" {e['wall_time_s_v0x'] / e['wall_time_s_v1_0']:.1f}x, {tag}",
                va="center", fontsize=7, color=INK)  # fmt: skip
    a2.set_xscale("log")
    a2.set_xlim(right=max(e["wall_time_s_v0x"] for e in exps) * 12)
    a2.set_yticks(list(ye))
    a2.set_yticklabels(names)
    a2.set_xlabel("measured experiment wall time [s]")
    a2.set_title("Canonical experiments (diffed at zero tolerance)")
    a2.legend(fontsize=7, loc="lower right")
    note = (
        "Measured wall-clock on one M1 (8 GB), CPU; not hardware latency or simulated cycles. "
        "Sources: results/benchmarks/core_m1.json, results/benchmarks/v1_0_reproduction.json"
    )
    _save(fig, out, "v10_performance.png", note, written)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=REPO / "figures")
    p.add_argument(
        "--v05",
        type=Path,
        default=None,
        help="v0.5 result directory (default: newest results/mitigation/experiment_*)",
    )
    args = p.parse_args()
    _style()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    v02(args.output_dir, written)
    v03(args.output_dir, written)
    v04(args.output_dir, written)
    v10(args.output_dir, written)
    d = args.v05
    if d is None:
        found = sorted((REPO / "results" / "mitigation").glob("experiment_*"))
        d = found[-1] if found else None
    if d is not None:
        v05(args.output_dir, written, d.resolve())
    for name in written:
        print(f"wrote {args.output_dir / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
