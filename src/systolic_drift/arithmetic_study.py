"""Matmul-level v0.4 arithmetic study: accumulation, block scaling and reduction structure.

NumPy only, seeded synthetic workloads, no model download. Three controlled sub-studies, each
changing one variable while every other choice is held fixed:

* ``S1 hopper_nc``: per-tensor FP8 E4M3 operands (identical across a row group); FP64 versus the
  Hopper-inspired accumulator at each promotion interval ``N_C``, for K = 256, 1024, 4096.
* ``S2 block_scaling``: FP64 accumulation; operand format and block size (16, 32, 64; only 32 is
  standard for MX and only 16 for NVFP4) under activation outlier channels of 1x, 10x, 100x.
* ``S3 reduction``: three operand formats; BF16 sequential accumulation in K chunks of 8 to 128
  (and full K), plus an FP32 accumulator. Input-quantisation error is identical within a format
  by construction, so any change across rows is accumulation error.

Every row reports ``quant_rel_l2`` (FP64 product of quantised operands vs FP64 product of the
unquantised operands), ``accum_rel_l2`` (accumulator output vs the quantised FP64 product) and
``total_rel_l2`` separately. ``accum_max_norm_rel`` is ``max|err| / max|ref_q|``; the DeepSeek-V3
report's "maximum relative error" for its K = 4096 random-matrix test does not state its
definition or distribution, so values here are comparable to it in kind only.
"""

import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from systolic_drift.accumulators import (
    AccumulatorResult,
    HopperAccumulatorConfig,
    SequentialAccumulatorConfig,
    hopper_inspired_matmul,
    sequential_matmul,
)
from systolic_drift.formats import (
    QuantizedOperand,
    is_standard_block_size,
    quantize_operand,
)

STUDY_SCHEMA_VERSION = "0.4"


@dataclass(frozen=True)
class StudySpec:
    """Sizes and sweeps. Defaults are the committed v0.4 study; tests use smaller values."""

    m: int = 16
    n: int = 64
    hopper_k: tuple[int, ...] = (256, 1024, 4096)
    promotion_intervals: tuple[int | None, ...] = (16, 32, 64, 128, 256, None)
    block_k: int = 1024
    block_formats: tuple[str, ...] = ("mxfp4", "mxfp8_e4m3", "nvfp4")
    block_sizes: tuple[int, ...] = (16, 32, 64)
    outlier_factors: tuple[float, ...] = (1.0, 10.0, 100.0)
    outlier_channels: tuple[int, ...] = (5, 300, 301, 777)
    reduction_formats: tuple[str, ...] = ("bf16", "mxfp8_e4m3", "mxfp4")
    chunk_sizes: tuple[int | None, ...] = (8, 16, 32, 64, 128, None)
    sr_seeds: tuple[int, ...] = (0, 1, 2)
    weight_std: float = 0.05
    seed: int = 0

    def validate(self) -> None:
        if self.m < 1 or self.n < 1 or self.block_k < 1 or not self.hopper_k:
            raise ValueError("m, n, block_k must be positive and hopper_k non-empty")
        if any(c >= self.block_k or c < 0 for c in self.outlier_channels):
            raise ValueError("outlier_channels must index into block_k")
        for nc in self.promotion_intervals:
            HopperAccumulatorConfig(promotion_interval=nc).validate()


def make_workload(
    m: int,
    k: int,
    n: int,
    seed: int,
    weight_std: float = 0.05,
    outlier_factor: float = 1.0,
    outlier_channels: tuple[int, ...] = (),
) -> tuple[np.ndarray, np.ndarray]:
    """Gaussian activations ``(M, K)`` with optional scaled K channels, Gaussian weights."""
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((m, k)).astype(np.float32)
    b = (rng.standard_normal((k, n)) * weight_std).astype(np.float32)
    if outlier_factor != 1.0 and outlier_channels:
        a[:, list(outlier_channels)] *= np.float32(outlier_factor)
    return a, b


def _rel_l2(pred: np.ndarray, ref: np.ndarray) -> float:
    den = float(np.linalg.norm(ref))
    num = float(np.linalg.norm(pred - ref))
    return num / den if den else (0.0 if num == 0 else math.inf)


def _scaled_product(qa: QuantizedOperand, qb: QuantizedOperand) -> np.ndarray:
    scale = float(qa.global_scale) * float(qb.global_scale)
    return (qa.values.astype(np.float64) @ qb.values.astype(np.float64)) * scale


def _row(
    study: str,
    a: np.ndarray,
    b: np.ndarray,
    qa: QuantizedOperand,
    qb: QuantizedOperand,
    acc: AccumulatorResult | None,
    outlier_channels: tuple[int, ...] = (),
    **fields: Any,
) -> dict[str, Any]:
    ref_exact = a.astype(np.float64) @ b.astype(np.float64)
    ref_q = _scaled_product(qa, qb)
    if acc is None:
        out = ref_q
    else:
        scale = float(qa.global_scale) * float(qb.global_scale)
        out = (acc.output * scale).astype(np.float32).astype(np.float64)
    err = out - ref_q
    max_ref = float(np.max(np.abs(ref_q)))
    stats = {} if acc is None else acc.stats
    macs = a.shape[0] * a.shape[1] * b.shape[1]
    normal = np.ones(a.shape[1], dtype=bool)
    normal[list(outlier_channels)] = False
    deq_a = qa.dequantized()
    return {
        "study": study,
        "m": a.shape[0],
        "k": a.shape[1],
        "n": b.shape[1],
        **fields,
        "operand_a_rel_l2": _rel_l2(deq_a, a.astype(np.float64)),
        "operand_a_rel_l2_non_outlier": _rel_l2(
            deq_a[:, normal], a[:, normal].astype(np.float64)
        ),
        "operand_a_saturated_fraction": qa.saturated / a.size,
        "quant_rel_l2": _rel_l2(ref_q, ref_exact),
        "accum_rel_l2": _rel_l2(out, ref_q),
        "total_rel_l2": _rel_l2(out, ref_exact),
        "accum_max_norm_rel": float(np.max(np.abs(err))) / max_ref if max_ref else 0.0,
        "num_macs": macs,
        "promotions": stats.get("promotions", 0),
        "promotions_per_mac": stats.get("promotions", 0) / macs,
        "adds_per_mac": stats.get("adds_per_mac", 1 if acc is not None else 0),
    }


def _hopper_study(spec: StudySpec) -> list[dict[str, Any]]:
    rows = []
    for k in spec.hopper_k:
        a, b = make_workload(spec.m, k, spec.n, spec.seed + k, spec.weight_std)
        qa = quantize_operand(a, "fp8_e4m3_tensor", axis=1)
        qb = quantize_operand(b, "fp8_e4m3_tensor", axis=0)
        base = {
            "format": "fp8_e4m3_tensor",
            "block_size": None,
            "standard_format": True,
        }
        rows.append(
            _row("S1_hopper_nc", a, b, qa, qb, None, **base, accumulator="fp64",
                 promotion_interval=None, chunk_size=None, outlier_factor=1.0)
        )  # fmt: skip
        for nc in spec.promotion_intervals:
            res = hopper_inspired_matmul(
                qa.values, qb.values, HopperAccumulatorConfig(promotion_interval=nc)
            )
            rows.append(
                _row("S1_hopper_nc", a, b, qa, qb, res, **base,
                     accumulator="hopper_inspired", promotion_interval=nc,
                     chunk_size=None, outlier_factor=1.0)
            )  # fmt: skip
        # Sensitivity to the two details the source leaves unstated (truncation direction and
        # whether the running accumulator takes part in alignment), at N_C = 128 and infinity.
        for nc in (128, None):
            for trunc, joint in (
                ("floor", False),
                ("toward_zero", True),
                ("floor", True),
            ):
                cfg = HopperAccumulatorConfig(
                    promotion_interval=nc, truncation=trunc, align_accumulator=joint
                )
                res = hopper_inspired_matmul(qa.values, qb.values, cfg)
                rows.append(
                    _row("S1b_hopper_assumptions", a, b, qa, qb, res, **base,
                         accumulator=f"hopper_inspired_{trunc}"
                         + ("_aligned_acc" if joint else ""),
                         promotion_interval=nc, chunk_size=None, outlier_factor=1.0)
                )  # fmt: skip
    return rows


def _block_study(spec: StudySpec) -> list[dict[str, Any]]:
    rows = []
    for factor in spec.outlier_factors:
        a, b = make_workload(
            spec.m, spec.block_k, spec.n, spec.seed, spec.weight_std, factor,
            spec.outlier_channels,
        )  # fmt: skip
        variants: list[tuple[str, int | None]] = [
            ("bf16", None),
            ("fp8_e4m3_tensor", None),
        ]
        variants += [(f, bs) for f in spec.block_formats for bs in spec.block_sizes]
        for fmt, bs in variants:
            qa = quantize_operand(a, fmt, axis=1, block_size=bs)
            qb = quantize_operand(b, fmt, axis=0, block_size=bs)
            rows.append(
                _row("S2_block_scaling", a, b, qa, qb, None, spec.outlier_channels,
                     format=fmt, block_size=bs,
                     standard_format=is_standard_block_size(fmt, bs), accumulator="fp64",
                     promotion_interval=None, chunk_size=None, outlier_factor=factor)
            )  # fmt: skip
    return rows


def _reduction_study(spec: StudySpec) -> list[dict[str, Any]]:
    rows = []
    for factor in (spec.outlier_factors[0], spec.outlier_factors[-1]):
        a, b = make_workload(
            spec.m, spec.block_k, spec.n, spec.seed + 1, spec.weight_std, factor,
            spec.outlier_channels,
        )  # fmt: skip
        for fmt in spec.reduction_formats:
            qa = quantize_operand(a, fmt, axis=1)
            qb = quantize_operand(b, fmt, axis=0)
            accs: list[tuple[str, SequentialAccumulatorConfig]] = [
                ("bf16_sequential", SequentialAccumulatorConfig("bf16", chunk_size=c))
                for c in spec.chunk_sizes
            ]
            accs.append(("fp32_sequential", SequentialAccumulatorConfig("fp32")))
            accs.append(
                (
                    "bf16_sequential_kahan",
                    SequentialAccumulatorConfig("bf16", compensation="kahan"),
                )
            )
            accs += [
                (
                    f"bf16_sequential_sr_seed{seed}",
                    SequentialAccumulatorConfig(
                        "bf16", rounding="stochastic", seed=seed
                    ),
                )
                for seed in spec.sr_seeds
            ]
            for name, cfg in accs:
                res = sequential_matmul(qa.values, qb.values, cfg)
                rows.append(
                    _row("S3_reduction", a, b, qa, qb, res, spec.outlier_channels,
                         format=fmt, block_size=None,
                         standard_format=True, accumulator=name, promotion_interval=None,
                         chunk_size=cfg.chunk_size, outlier_factor=factor)
                )  # fmt: skip
    return rows


def run_arithmetic_study(spec: StudySpec | None = None) -> list[dict[str, Any]]:
    """Run S1, S2 and S3 and return one flat row per measured configuration."""
    spec = spec or StudySpec()
    spec.validate()
    rows = _hopper_study(spec) + _block_study(spec) + _reduction_study(spec)
    keyed = [{"row_id": study_row_key(r), **r} for r in rows]
    ids = [r["row_id"] for r in keyed]
    if len(set(ids)) != len(ids):
        raise RuntimeError("Duplicate study row identifiers")
    return keyed


# --------------------------------------------------------------------------------------------
# Artifacts
# --------------------------------------------------------------------------------------------


def _fmt(x: Any) -> str:
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.3e}"
    return str(x)


def _table(rows: list[dict[str, Any]], cols: list[str]) -> list[str]:
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join([" --- "] * len(cols)) + "|"]
    out += ["| " + " | ".join(_fmt(r.get(c)) for c in cols) + " |" for r in rows]
    return out


def summarize_study(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compact machine-readable findings derived from the rows (no interpretation)."""
    s1 = [r for r in rows if r["study"].startswith("S1") and r["accumulator"] != "fp64"]
    hopper = {
        f"K{r['k']}_{r['accumulator']}_nc{r['promotion_interval'] or 'inf'}": {
            "accum_rel_l2": r["accum_rel_l2"],
            "accum_max_norm_rel": r["accum_max_norm_rel"],
            "quant_rel_l2": r["quant_rel_l2"],
            "promotions_per_mac": r["promotions_per_mac"],
        }
        for r in s1
    }
    block_rows = [r for r in rows if r["study"] == "S2_block_scaling"]
    block = {
        f"{r['format']}_b{r['block_size'] or 'na'}_x{r['outlier_factor']:g}": {
            "quant_rel_l2": r["quant_rel_l2"],
            "operand_a_rel_l2_non_outlier": r["operand_a_rel_l2_non_outlier"],
            "operand_a_saturated_fraction": r["operand_a_saturated_fraction"],
        }
        for r in block_rows
    }
    s3 = [r for r in rows if r["study"] == "S3_reduction"]
    reduction = {
        f"{r['format']}_{r['accumulator']}_c{r['chunk_size'] or 'full'}_x"
        f"{r['outlier_factor']:g}": {
            "quant_rel_l2": r["quant_rel_l2"],
            "accum_rel_l2": r["accum_rel_l2"],
        }
        for r in s3
    }
    return {
        "hopper_accumulation": hopper,
        "block_scaling": block,
        "reduction": reduction,
    }


def render_study_report(rows: list[dict[str, Any]], manifest: dict[str, Any]) -> str:
    out = [
        f"# SystolicDrift v0.4 arithmetic study: `{manifest['experiment_id']}`",
        "",
        (
            "Matmul-level, NumPy-only, seeded synthetic Gaussian workloads (no model). All results are "
            "software emulation; no accelerator was measured. `quant` = FP64 product of quantised "
            "operands vs FP64 product of the originals; `accum` = accumulator output vs the quantised "
            "FP64 product; `total` = output vs the original FP64 product (all relative L2). "
            "`accum max-norm` = max|err| / max|ref_q|. Operation counts are analytical."
        ),
        "",
        "## S1. Hopper-inspired accumulation vs promotion interval N_C",
        "",
        (
            "Per-tensor FP8 E4M3 operands, identical for every row of one K. Accumulator: 32-product "
            "alignment, 14-bit products and accumulator, truncation toward zero, FP32 promotion "
            "(paper-derived from DeepSeek-V3 3.3.2 / 3.5.2; not validated on Hopper hardware). "
            "`N_C = -` with accumulator `fp64` is the FP64 reference row."
        ),
        "",
    ]
    s1 = [r for r in rows if r["study"] == "S1_hopper_nc"]
    out += _table(
        s1,
        ["k", "accumulator", "promotion_interval", "quant_rel_l2", "accum_rel_l2",
         "accum_max_norm_rel", "total_rel_l2", "promotions_per_mac"],
    )  # fmt: skip
    out += [
        "",
        "### S1b. Sensitivity to unstated details of the source",
        "",
        (
            "Same operands as S1. The DeepSeek-V3 text says products are truncated but not in which "
            "direction (toward zero, or toward minus infinity as a two's-complement right shift "
            "would), and does not say whether the running accumulator takes part in the 32-product "
            "alignment. Rows below vary those two assumptions; S1 uses toward-zero, not aligned."
        ),
        "",
    ]
    s1b = [r for r in rows if r["study"] == "S1b_hopper_assumptions"]
    out += _table(
        s1b,
        [
            "k",
            "accumulator",
            "promotion_interval",
            "accum_rel_l2",
            "accum_max_norm_rel",
        ],
    )
    out += [
        "",
        "## S2. Block scaling: format, block size and outlier channels",
        "",
        (
            f"K = {manifest['spec']['block_k']}, FP64 accumulation, so every value is input "
            f"quantisation error. Outlier channels {manifest['spec']['outlier_channels']} of the "
            "activation are multiplied by the outlier factor (channels 300 and 301 share a block). "
            "`standard_format = False` marks block sizes that are not the specified ones (MX: 32, "
            "NVFP4: 16): they are research variants, not OCP MX or NVFP4. "
            "`operand_a_rel_l2_non_outlier` is the activation error on the other channels only; "
            "`operand_a_saturated_fraction` is the share of activation elements clamped to the "
            "element maximum by the format's scale rule."
        ),
        "",
    ]
    s2 = [r for r in rows if r["study"] == "S2_block_scaling"]
    out += _table(
        s2,
        ["outlier_factor", "format", "block_size", "standard_format", "operand_a_rel_l2",
         "operand_a_rel_l2_non_outlier", "operand_a_saturated_fraction", "quant_rel_l2"],
    )  # fmt: skip
    out += [
        "",
        "## S3. Reduction structure with quantised operands",
        "",
        (
            "Same operands within a format (so `quant` is constant per format and outlier factor); "
            "BF16 sequential accumulation in K chunks (partial sums then summed in K order) or full K, "
            "and an FP32 sequential reference. Any change in `accum` across rows is reduction "
            "structure only."
        ),
        "",
    ]
    s3 = [r for r in rows if r["study"] == "S3_reduction"]
    out += _table(
        s3,
        ["outlier_factor", "format", "accumulator", "chunk_size", "quant_rel_l2",
         "accum_rel_l2", "total_rel_l2"],
    )  # fmt: skip
    out += [
        "",
        "## Limitations",
        "",
        (
            "- Synthetic Gaussian data with planted channel outliers; real activations are studied at "
            "model level (`results/arithmetic_impact/`)."
        ),
        (
            "- The Hopper-inspired model follows one published description; group alignment details, "
            "accumulator participation in alignment and truncation direction are assumptions "
            "(see docs/methods/arithmetic-formats.md)."
        ),
        "- Non-standard block sizes are labelled and are not MX or NVFP4.",
        "- No simulated cycles or measured runtime are reported; promotion counts are analytical.",
        "",
        "## Reproduction",
        "",
        "```bash",
        manifest.get("command", "uv run python scripts/run_arithmetic_study.py"),
        "```",
        "",
    ]
    return "\n".join(out)


def _make_study_figures(rows: list[dict[str, Any]], fig_dir: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    names = []

    s1 = [
        r for r in rows if r["study"] == "S1_hopper_nc" and r["accumulator"] != "fp64"
    ]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for k in sorted({r["k"] for r in s1}):
        pts = [r for r in s1 if r["k"] == k]
        xs = [
            r["promotion_interval"]
            or 2 * max(p["promotion_interval"] or 0 for p in pts)
            for r in pts
        ]
        ax.plot(xs, [r["accum_rel_l2"] for r in pts], marker="o", label=f"K={k}")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("promotion interval N_C (rightmost point: no promotion)")
    ax.set_ylabel("accumulation rel L2 vs FP64 (same FP8 operands)")
    ax.set_title("Hopper-inspired 14-bit accumulation (emulated)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "hopper_accumulation_vs_nc.png", dpi=150)
    plt.close(fig)
    names.append("hopper_accumulation_vs_nc.png")

    s2 = [r for r in rows if r["study"] == "S2_block_scaling" and r["block_size"]]
    factors = sorted({r["outlier_factor"] for r in s2})
    fig, axes = plt.subplots(1, len(factors), figsize=(4.4 * len(factors), 4), sharey=True,
                             squeeze=False)  # fmt: skip
    for ax, f in zip(axes[0], factors, strict=True):
        for fmt in sorted({r["format"] for r in s2}):
            pts = [r for r in s2 if r["format"] == fmt and r["outlier_factor"] == f]
            ax.plot([r["block_size"] for r in pts], [r["quant_rel_l2"] for r in pts],
                    marker="o", label=fmt)  # fmt: skip
            std = [r for r in pts if r["standard_format"]]
            ax.scatter([r["block_size"] for r in std], [r["quant_rel_l2"] for r in std],
                       s=120, facecolors="none", edgecolors="k")  # fmt: skip
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_title(f"outlier factor {f:g}x")
        ax.set_xlabel("block size (circled: specified size)")
        ax.grid(True, which="both", alpha=0.3)
    axes[0][0].set_ylabel("output rel L2 from input quantisation")
    axes[0][-1].legend(fontsize=8)
    fig.suptitle("Block scaling under activation outlier channels (FP64 accumulation)")
    fig.tight_layout()
    fig.savefig(fig_dir / "block_scaling_vs_outliers.png", dpi=150)
    plt.close(fig)
    names.append("block_scaling_vs_outliers.png")
    return names


def write_study_artifacts(
    rows: list[dict[str, Any]],
    spec: StudySpec,
    environment: dict[str, Any],
    output_root: Path,
    exp_id: str,
    command: str | None = None,
    make_figures: bool = True,
) -> Path:
    """Write ``manifest.json``, ``study.csv``, ``summary.json``, ``report.md`` and figures."""
    out_dir = Path(output_root) / f"experiment_{exp_id}"
    out_dir.mkdir(parents=True, exist_ok=False)
    manifest = {
        "experiment_id": exp_id,
        "schema_version": STUDY_SCHEMA_VERSION,
        "kind": "arithmetic_study",
        "spec": asdict(spec),
        "environment": environment,
        "data": "synthetic Gaussian, NumPy PCG64, seeds derived from spec.seed",
        **({"command": command} if command else {}),
    }
    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    fieldnames: list[str] = []
    for r in rows:
        fieldnames += [k for k in r if k not in fieldnames]
    with open(out_dir / "study.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: ("" if v is None else v) for k, v in r.items()})
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summarize_study(rows), f, indent=2)
        f.write("\n")
    if make_figures:
        _make_study_figures(rows, out_dir / "figures")
    (out_dir / "report.md").write_text(
        render_study_report(rows, manifest), encoding="utf-8"
    )
    return out_dir


def study_row_key(row: dict[str, Any]) -> str:
    """Stable identifier of a study row (used as the CI comparison key)."""
    nc = row["promotion_interval"]
    if row["accumulator"].startswith("hopper_inspired"):
        nc_tag = "inf" if nc is None else str(nc)
    else:
        nc_tag = "na"
    chunk = row["chunk_size"]
    chunk_tag = (
        ("full" if chunk is None else str(chunk))
        if "sequential" in row["accumulator"]
        else "na"
    )
    parts = [
        row["study"],
        f"k{row['k']}",
        row["format"],
        f"b{row['block_size'] or 'na'}",
        row["accumulator"],
        f"nc{nc_tag}",
        f"c{chunk_tag}",
        f"x{row['outlier_factor']:g}",
    ]
    return ".".join(str(p) for p in parts)
