"""Named arithmetic configuration sets for the model-level experiment.

``v0.2`` is the original set (``experiment.DEFAULT_CONFIGS``). The v0.4 sets are arranged so that
each configuration differs from a declared partner in exactly one variable:

* ``v0.4-accumulation``: identical per-tensor-scaled FP8 E4M3 operands; FP64 accumulation versus
  the Hopper-inspired 14-bit accumulator at promotion intervals ``N_C`` of 16, 32, 64, 128, 256
  and infinity. Only the accumulator (and N_C) changes.
* ``v0.4-formats``: FP64 accumulation for every entry, so only the operand format changes
  (BF16, unscaled FP8, per-tensor FP8, MXFP8, MXFP4, NVFP4 with 1D and 2D weight blocks).
* ``v0.4-mitigation``: identical BF16 operands; sequential full-K BF16 accumulation (the v0.2
  worst case) versus stochastic rounding, Kahan compensation, fixed 16-element partial
  reductions, and an FP32 accumulator.

``v0.5-weight-formats``: BF16 activations and FP64 accumulation for every entry, so only the
*weight* format changes (MXFP4, NVFP4, MXFP8 E4M3, BF16). This is the weight-only quantisation
family of the v0.5 mitigation study, whose cost axis is weight storage bits.

``v0.4`` is the union of the v0.4 sets. The FP64-accumulated entries are the partners that separate input
quantisation from accumulation error.
"""

from systolic_drift.accumulators import (
    HopperAccumulatorConfig,
    SequentialAccumulatorConfig,
)
from systolic_drift.emulator import EmulatorConfig, FP64AccumulatorConfig
from systolic_drift.experiment import DEFAULT_CONFIGS, NamedConfig

HOPPER_PROMOTION_INTERVALS: tuple[int | None, ...] = (16, 32, 64, 128, 256, None)


def _nc_label(nc: int | None) -> str:
    return "inf" if nc is None else str(nc)


_FP8T_FP64 = NamedConfig(
    "fp8t_fp64acc",
    EmulatorConfig("fp8_e4m3_tensor", FP64AccumulatorConfig()),
    "FP8 E4M3 operands with one FP32 scale per tensor (amax / 448), FP64 accumulation. "
    "Reference for the Hopper-inspired sweep: input quantisation only.",
)

ACCUMULATION_CONFIGS: tuple[NamedConfig, ...] = (
    _FP8T_FP64,
    *(
        NamedConfig(
            f"fp8t_hopper_nc{_nc_label(nc)}",
            EmulatorConfig(
                "fp8_e4m3_tensor", HopperAccumulatorConfig(promotion_interval=nc)
            ),
            "Same per-tensor FP8 operands as fp8t_fp64acc; Hopper-inspired accumulation "
            "(32-product alignment, 14-bit products and accumulator, truncation toward zero) "
            f"promoted to FP32 every N_C = {_nc_label(nc)} products. Versus fp8t_fp64acc: "
            "accumulator only (paper-derived emulator, not Hopper hardware).",
        )
        for nc in HOPPER_PROMOTION_INTERVALS
    ),
)

FORMAT_CONFIGS: tuple[NamedConfig, ...] = (
    NamedConfig(
        "bf16_fp64acc",
        EmulatorConfig("bf16", FP64AccumulatorConfig()),
        "BF16 operands (element-wise RNE), FP64 accumulation.",
    ),
    NamedConfig(
        "fp8e4m3_fp64acc",
        EmulatorConfig("fp8_e4m3", FP64AccumulatorConfig()),
        "Unscaled FP8 E4M3 operands (saturating, no scale; as in v0.2), FP64 accumulation.",
    ),
    _FP8T_FP64,
    NamedConfig(
        "mxfp8e4m3_fp64acc",
        EmulatorConfig("mxfp8_e4m3", FP64AccumulatorConfig()),
        "OCP MXFP8 (E4M3 elements, 32-element blocks along K, E8M0 scales), FP64 accumulation.",
    ),
    NamedConfig(
        "mxfp4_fp64acc",
        EmulatorConfig("mxfp4", FP64AccumulatorConfig()),
        "OCP MXFP4 (E2M1 elements, 32-element blocks along K, E8M0 scales), FP64 accumulation.",
    ),
    NamedConfig(
        "nvfp4_fp64acc",
        EmulatorConfig("nvfp4", FP64AccumulatorConfig()),
        "NVFP4 (E2M1, E4M3 scale per 16 elements along K, FP32 tensor scale), 1D blocks for "
        "both operands, FP64 accumulation.",
    ),
    NamedConfig(
        "nvfp4w2d_fp64acc",
        EmulatorConfig("nvfp4", FP64AccumulatorConfig(), weight_block_2d=True),
        "NVFP4 with 16x16 weight blocks (TE's default for weights), 1x16 activation blocks, "
        "FP64 accumulation. Versus nvfp4_fp64acc: weight block geometry only.",
    ),
)

MITIGATION_CONFIGS: tuple[NamedConfig, ...] = (
    NamedConfig(
        "bf16_bf16acc_seq_rne",
        EmulatorConfig("bf16", SequentialAccumulatorConfig("bf16")),
        "BF16 operands, BF16 accumulator, sequential full-K reduction, round-to-nearest-even "
        "(numerically identical to the v0.2 output-stationary M-N-K schedule).",
    ),
    NamedConfig(
        "bf16_bf16acc_seq_sr",
        EmulatorConfig(
            "bf16", SequentialAccumulatorConfig("bf16", rounding="stochastic")
        ),
        "As bf16_bf16acc_seq_rne with stochastic rounding (seed 0, 16 random bits per "
        "rounding). Versus seq_rne: rounding policy only.",
    ),
    NamedConfig(
        "bf16_bf16acc_seq_kahan",
        EmulatorConfig(
            "bf16", SequentialAccumulatorConfig("bf16", compensation="kahan")
        ),
        "As bf16_bf16acc_seq_rne with Kahan compensation held in BF16 (one extra register, "
        "4 adds per MAC). Versus seq_rne: compensation only.",
    ),
    NamedConfig(
        "bf16_bf16acc_chunk16_rne",
        EmulatorConfig("bf16", SequentialAccumulatorConfig("bf16", chunk_size=16)),
        "As bf16_bf16acc_seq_rne but reduced in fixed 16-element K chunks whose BF16 partial "
        "sums are then summed in K order. Versus seq_rne: reduction structure only.",
    ),
    NamedConfig(
        "bf16_fp32acc_seq_rne",
        EmulatorConfig("bf16", SequentialAccumulatorConfig("fp32")),
        "BF16 operands, FP32 accumulator, sequential. Versus seq_rne: accumulator precision only.",
    ),
)


WEIGHT_FORMAT_CONFIGS: tuple[NamedConfig, ...] = tuple(
    NamedConfig(
        f"a16_w{label}_fp64acc",
        EmulatorConfig("bf16", FP64AccumulatorConfig(), weight_format=fmt),
        f"BF16 activations, {desc} weights, FP64 accumulation. Versus the other a16_w* "
        "entries: weight format only.",
    )
    for label, fmt, desc in (
        ("mxfp4", "mxfp4", "OCP MXFP4 (E2M1, 32-element K blocks, E8M0 scales)"),
        (
            "nvfp4",
            "nvfp4",
            "NVFP4 (E2M1, E4M3 scale per 16 along K, FP32 tensor scale)",
        ),
        ("mxfp8", "mxfp8_e4m3", "OCP MXFP8 E4M3 (32-element K blocks, E8M0 scales)"),
        ("bf16", "bf16", "BF16"),
    )
)


def _union(*sets: tuple[NamedConfig, ...]) -> tuple[NamedConfig, ...]:
    seen: dict[str, NamedConfig] = {}
    for s in sets:
        for c in s:
            seen.setdefault(c.label, c)
    return tuple(seen.values())


CONFIG_SETS: dict[str, tuple[NamedConfig, ...]] = {
    "v0.2": DEFAULT_CONFIGS,
    "v0.4-accumulation": ACCUMULATION_CONFIGS,
    "v0.4-formats": FORMAT_CONFIGS,
    "v0.4-mitigation": MITIGATION_CONFIGS,
    "v0.4": _union(ACCUMULATION_CONFIGS, FORMAT_CONFIGS, MITIGATION_CONFIGS),
    "v0.5-weight-formats": WEIGHT_FORMAT_CONFIGS,
}
