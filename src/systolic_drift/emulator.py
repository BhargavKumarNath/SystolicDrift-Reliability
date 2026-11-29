"""Compose an operand format with an accumulator model into one matmul emulator (v0.4 Core).

An :class:`EmulatorConfig` declares two independent choices, so experiments can change one at a
time:

* the **operand format** of the activation ``A`` (blocks along K, axis 1) and of the weight ``B``
  (blocks along K, axis 0), from :mod:`systolic_drift.formats`;
* the **accumulator**: FP64 (``FP64AccumulatorConfig``), the Hopper-inspired emulator or a
  sequential policy (:mod:`systolic_drift.accumulators`), or the cycle-stepped systolic array
  (``SystolicConfig`` with ``input_dtype="fp32"``; the operand values are already quantised and
  exactly representable in float32, so its own quantisation step is the identity).

Numerics of :meth:`MatmulEmulator.matmul`::

    qa = quantize(A, fmt_a, axis=1); qb = quantize(B, fmt_b, axis=0)
    acc = accumulator(qa.values, qb.values)               # sums exact products
    C = acc * (qa.global_scale * qb.global_scale)          # epilogue, scale product in float64

For a float32-valued accumulator and a non-unit scale the epilogue result is rounded once to
float32 (round-to-nearest-even). With the FP64 accumulator the result stays float64 so that no
extra rounding is hidden. :meth:`MatmulEmulator.quantized_reference` is the FP64 product of the
same quantised operands with the same scales: the reference that isolates accumulation error
from input-quantisation error.
"""

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from systolic_drift.accumulators import (
    HopperAccumulatorConfig,
    SequentialAccumulatorConfig,
    fp64_matmul,
    hopper_inspired_matmul,
    sequential_matmul,
)
from systolic_drift.formats import (
    SUPPORTED_OPERAND_FORMATS,
    QuantizedOperand,
    quantize_operand,
)
from systolic_drift.simulator import SystolicArraySimulator, SystolicConfig


@dataclass(frozen=True)
class FP64AccumulatorConfig:
    """FP64 BLAS accumulation: isolates the operand format (not a mathematically exact sum)."""

    kind: str = "fp64"


AccumulatorConfig = (
    FP64AccumulatorConfig
    | HopperAccumulatorConfig
    | SequentialAccumulatorConfig
    | SystolicConfig
)


@dataclass(frozen=True)
class EmulatorConfig:
    """Operand formats plus accumulator. ``weight_format=None`` reuses ``operand_format``."""

    operand_format: str
    accumulator: AccumulatorConfig = field(default_factory=FP64AccumulatorConfig)
    weight_format: str | None = None
    weight_block_2d: bool = False

    @property
    def activation_format(self) -> str:
        return self.operand_format

    @property
    def resolved_weight_format(self) -> str:
        return self.weight_format or self.operand_format

    def validate(self) -> None:
        for fmt in (self.activation_format, self.resolved_weight_format):
            if fmt not in SUPPORTED_OPERAND_FORMATS:
                raise ValueError(
                    f"Unsupported operand format '{fmt}'; supported: {SUPPORTED_OPERAND_FORMATS}"
                )
        if self.weight_block_2d and self.resolved_weight_format != "nvfp4":
            raise ValueError("weight_block_2d is only defined for nvfp4 weights")
        acc = self.accumulator
        if isinstance(acc, SystolicConfig):
            if acc.input_dtype != "fp32" or not acc.quantize_inputs:
                raise ValueError(
                    "A SystolicConfig accumulator must use input_dtype='fp32' (operands are "
                    "quantised by the emulator's format, not by the simulator)"
                )
            SystolicArraySimulator(acc)  # validates geometry, dataflow and acc_dtype
        elif isinstance(acc, (HopperAccumulatorConfig, SequentialAccumulatorConfig)):
            acc.validate()
        elif not isinstance(acc, FP64AccumulatorConfig):
            raise TypeError(f"Unsupported accumulator config {type(acc).__name__}")


@dataclass
class EmulationResult:
    """Emulated matmul output with stats; mirrors ``SimulationResult`` (output, stats, config)."""

    output: np.ndarray
    stats: dict[str, Any]
    config: EmulatorConfig


class MatmulEmulator:
    """Quantise both operands, accumulate their products, apply per-tensor scales."""

    def __init__(self, config: EmulatorConfig) -> None:
        config.validate()
        self.config = config
        acc = config.accumulator
        self._systolic = (
            SystolicArraySimulator(acc) if isinstance(acc, SystolicConfig) else None
        )

    def quantize(
        self, a: np.ndarray, b: np.ndarray
    ) -> tuple[QuantizedOperand, QuantizedOperand]:
        if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
            raise ValueError(f"Incompatible shapes for matmul: {a.shape} and {b.shape}")
        qa = quantize_operand(a, self.config.activation_format, axis=1)
        qb = quantize_operand(
            b,
            self.config.resolved_weight_format,
            axis=0,
            block_2d=self.config.weight_block_2d,
        )
        return qa, qb

    def quantized_reference(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """FP64 product of the quantised operands with their scales (no accumulator error)."""
        qa, qb = self.quantize(a, b)
        scale = float(qa.global_scale) * float(qb.global_scale)
        return (qa.values.astype(np.float64) @ qb.values.astype(np.float64)) * scale

    def matmul(self, a: np.ndarray, b: np.ndarray) -> EmulationResult:
        qa, qb = self.quantize(a, b)
        acc = self.config.accumulator
        if self._systolic is not None:
            sim = self._systolic.matmul(qa.values, qb.values)
            raw = np.asarray(sim.output, dtype=np.float64)
            stats: dict[str, Any] = asdict(sim.stats)
            fp32_valued = self._systolic.acc_dtype != "fp64"
        elif isinstance(acc, HopperAccumulatorConfig):
            res = hopper_inspired_matmul(qa.values, qb.values, acc)
            raw, stats, fp32_valued = res.output, dict(res.stats), True
        elif isinstance(acc, SequentialAccumulatorConfig):
            res = sequential_matmul(qa.values, qb.values, acc)
            raw, stats, fp32_valued = res.output, dict(res.stats), True
        else:
            res = fp64_matmul(qa.values, qb.values)
            raw, stats, fp32_valued = res.output, dict(res.stats), False

        scale = float(qa.global_scale) * float(qb.global_scale)
        out = raw * scale
        if fp32_valued:
            out = out.astype(np.float32).astype(np.float64)
        stats["activation_format"] = qa.format
        stats["weight_format"] = qb.format
        return EmulationResult(output=out, stats=stats, config=self.config)


def config_summary(config: SystolicConfig | EmulatorConfig) -> dict[str, str]:
    """Short, human-readable columns describing a configuration (for reports and tables)."""
    if isinstance(config, SystolicConfig):
        return {
            "operands": config.input_dtype,
            "accumulator": config.acc_dtype,
            "reduction": f"systolic {config.dataflow} {config.loop_order}",
            "array": f"{config.array_rows}x{config.array_cols}",
        }
    acc = config.accumulator
    operands = config.activation_format
    if config.resolved_weight_format != operands or config.weight_block_2d:
        w = config.resolved_weight_format + (" 2D" if config.weight_block_2d else "")
        operands = f"A {operands} / W {w}"
    if isinstance(acc, SystolicConfig):
        accumulator = acc.acc_dtype
        reduction = f"systolic {acc.dataflow} {acc.loop_order}"
        array = f"{acc.array_rows}x{acc.array_cols}"
    elif isinstance(acc, HopperAccumulatorConfig):
        nc = "inf" if acc.promotion_interval is None else str(acc.promotion_interval)
        accumulator = (
            f"hopper-inspired {acc.product_bits}b/{acc.accumulator_bits}b, FP32 outer"
        )
        reduction = f"groups of {acc.effective_group_size}, N_C={nc}, {acc.truncation}"
        array = "n/a"
    elif isinstance(acc, SequentialAccumulatorConfig):
        policy = acc.rounding + ("+kahan" if acc.compensation == "kahan" else "")
        accumulator = f"{acc.acc_dtype} {policy}"
        chunk = "full K" if acc.chunk_size is None else f"K chunks of {acc.chunk_size}"
        reduction = f"sequential, {chunk}"
        array = "n/a"
    else:
        accumulator, reduction, array = "fp64", "BLAS", "n/a"
    return {
        "operands": operands,
        "accumulator": accumulator,
        "reduction": reduction,
        "array": array,
    }
