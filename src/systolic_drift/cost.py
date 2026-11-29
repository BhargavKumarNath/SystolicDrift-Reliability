"""Analytical arithmetic cost of an emulated matmul (v0.5 Core).

These are exact, deterministic **operation and storage counts** derived from a configuration and
a GEMM shape. They are not simulated cycles (the idealised systolic cycle model in
:mod:`systolic_drift.simulator` does not depend on accumulator precision, so it cannot separate
the strategies compared in v0.5) and they are not measured runtime or energy. They are proxies
whose assumptions are stated here so that a Pareto frontier built on them can be re-derived and
challenged.

Counted quantities, for ``C (M, N) = A (M, K) @ B (K, N)`` under an
:class:`~systolic_drift.emulator.EmulatorConfig`:

``num_macs``
    ``M * K * N``.
``activation_storage_bits`` / ``weight_storage_bits``
    Bits needed to store the quantised operand: elements times element width, plus every scale
    the format defines (OCP MX: one 8-bit E8M0 scale per 32 elements along K; NVFP4: one 8-bit
    E4M3 scale per 16 elements along K, or per 16x16 block with 2D weight scaling, plus one
    32-bit FP32 tensor scale; per-tensor FP8: one 32-bit scale). A partial last block still
    stores one scale. These follow the format definitions in :mod:`systolic_drift.formats`.
``acc_adds``
    Inner-accumulator additions, counted as the emulator executes them (the first addition into
    a zero-initialised accumulator is counted). Sequential: ``K`` per output, plus one per chunk
    when K is reduced in chunks; Kahan compensation executes 4 additions per term. Hopper-inspired:
    ``K`` per output (``G - 1`` adder-tree additions per alignment group of ``G`` products plus one
    accumulation). FP64: ``K`` per output.
``acc_add_bits``
    The primary accumulator cost proxy: every addition weighted by the significand width (with the
    implicit bit) of the format it is performed in: BF16 8, FP16 11, FP32 24, FP64 53, and the
    configured ``product_bits`` / ``accumulator_bits`` (14 by default) for the Hopper-inspired
    inner adds. Each FP32 promotion add counts 24. This assumes adder cost grows linearly with
    significand width, a first-order proxy only: real floating-point adder area and energy also
    depend on alignment shifters, normalisation and pipelining, which are not modelled.
``promotion_fp32_adds``
    FP32 additions moving the Hopper-inspired inner accumulator to the FP32 outer accumulator:
    ``ceil(K / N_C)`` per output (``1`` for ``N_C = infinity``).
``acc_state_bits_per_output``
    Accumulator register state per output in a streaming realisation: one register in the
    accumulator's storage width (BF16/FP16 16, FP32 32, FP64 64); Kahan holds a second
    (compensation) register; chunked reduction holds a chunk partial plus a running total. The
    Hopper-inspired model counts its ``accumulator_bits`` significand bits (the source does not
    describe the inner accumulator's exponent or range) plus the 32-bit FP32 outer register.
``random_bits``
    Random bits consumed by stochastic rounding (16 per rounding, as in
    :func:`systolic_drift.accumulators.sequential_matmul`).

The multiplier is not costed. Within each v0.5 comparison the multiplier operands are fixed (the
accumulator families) or the weights would in practice be dequantised before multiplication
(the weight-format family, whose cost axis is weight storage).
"""

from dataclasses import asdict, dataclass

from systolic_drift.accumulators import (
    HopperAccumulatorConfig,
    SequentialAccumulatorConfig,
)
from systolic_drift.dtypes import normalize_dtype_name
from systolic_drift.emulator import EmulatorConfig, FP64AccumulatorConfig
from systolic_drift.formats import MX_BLOCK_SIZE, NVFP4_BLOCK_SIZE

SIGNIFICAND_BITS: dict[str, int] = {"bf16": 8, "fp16": 11, "fp32": 24, "fp64": 53}
STORAGE_BITS: dict[str, int] = {"bf16": 16, "fp16": 16, "fp32": 32, "fp64": 64}

ELEMENT_BITS: dict[str, int] = {
    "fp32": 32,
    "bf16": 16,
    "fp16": 16,
    "fp8_e4m3": 8,
    "fp8_e5m2": 8,
    "fp8_e4m3_tensor": 8,
    "mxfp8_e4m3": 8,
    "mxfp8_e5m2": 8,
    "mxfp4": 4,
    "nvfp4": 4,
}
_MX_FORMATS = ("mxfp4", "mxfp8_e4m3", "mxfp8_e5m2")
SCALE_BITS = 8  # E8M0 (MX) and E4M3 (NVFP4) block scales
TENSOR_SCALE_BITS = 32  # FP32 per-tensor scale


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def operand_storage_bits(
    fmt: str, rows: int, cols: int, axis: int, block_2d: bool = False
) -> int:
    """Exact storage bits of a ``(rows, cols)`` operand with blocks along ``axis``."""
    if fmt not in ELEMENT_BITS:
        raise ValueError(f"Unknown operand format '{fmt}'")
    if axis not in (0, 1):
        raise ValueError(f"axis must be 0 or 1, got {axis}")
    for name, v in (("rows", rows), ("cols", cols)):
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise ValueError(f"{name} must be a positive int, got {v!r}")
    if block_2d and fmt != "nvfp4":
        raise ValueError("block_2d is only defined for nvfp4")
    bits = rows * cols * ELEMENT_BITS[fmt]
    k = rows if axis == 0 else cols
    other = cols if axis == 0 else rows
    if fmt == "fp8_e4m3_tensor":
        bits += TENSOR_SCALE_BITS
    elif fmt in _MX_FORMATS:
        bits += SCALE_BITS * _ceil_div(k, MX_BLOCK_SIZE) * other
    elif fmt == "nvfp4":
        if block_2d:
            blocks = _ceil_div(rows, NVFP4_BLOCK_SIZE) * _ceil_div(
                cols, NVFP4_BLOCK_SIZE
            )
        else:
            blocks = _ceil_div(k, NVFP4_BLOCK_SIZE) * other
        bits += SCALE_BITS * blocks + TENSOR_SCALE_BITS
    return bits


@dataclass(frozen=True)
class MatmulCost:
    """Analytical counts for one ``(M, K) @ (K, N)`` emulated matmul (see module docstring)."""

    m: int
    k: int
    n: int
    num_macs: int
    activation_storage_bits: int
    weight_storage_bits: int
    acc_adds: int
    acc_add_bits: int
    promotion_fp32_adds: int
    acc_state_bits_per_output: int
    random_bits: int

    @property
    def num_outputs(self) -> int:
        return self.m * self.n

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


def _sequential(acc: SequentialAccumulatorConfig, k: int) -> tuple[int, int, int, int]:
    """(adds, add bits, state bits, random bits) per output element."""
    name = normalize_dtype_name(acc.acc_dtype)
    cs = acc.chunk_size
    chunks = 1 if cs is None or cs >= k else _ceil_div(k, cs)
    extra = chunks if chunks > 1 else 0
    kahan = acc.compensation == "kahan"
    adds = (k + extra) * (4 if kahan else 1)
    registers = (2 if kahan else 1) * (2 if chunks > 1 else 1)
    # Roundings per output, mirroring accumulators.sequential_matmul's own count.
    roundings = 5 * k + 4 * extra if kahan else 2 * k + extra
    random = 16 * roundings if acc.rounding == "stochastic" else 0
    return adds, adds * SIGNIFICAND_BITS[name], registers * STORAGE_BITS[name], random


def matmul_cost(config: EmulatorConfig, m: int, k: int, n: int) -> MatmulCost:
    """Analytical cost of ``config`` on an ``(m, k) @ (k, n)`` matmul."""
    if not isinstance(config, EmulatorConfig):
        raise TypeError(
            f"matmul_cost needs an EmulatorConfig, got {type(config).__name__}; the "
            "cycle-stepped SystolicConfig reports simulated cycles instead"
        )
    config.validate()
    for name, v in (("m", m), ("k", k), ("n", n)):
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise ValueError(f"{name} must be a positive int, got {v!r}")
    outputs = m * n
    acc = config.accumulator
    promotions = 0
    random = 0
    if isinstance(acc, SequentialAccumulatorConfig):
        adds, add_bits, state, random = _sequential(acc, k)
    elif isinstance(acc, HopperAccumulatorConfig):
        groups = _ceil_div(k, acc.effective_group_size)
        nc = acc.promotion_interval
        promotions = 1 if nc is None else _ceil_div(k, nc)
        adds = k
        add_bits = (
            (k - groups) * acc.product_bits
            + groups * acc.accumulator_bits
            + promotions * SIGNIFICAND_BITS["fp32"]
        )
        state = acc.accumulator_bits + STORAGE_BITS["fp32"]
    elif isinstance(acc, FP64AccumulatorConfig):
        adds, add_bits, state = k, k * SIGNIFICAND_BITS["fp64"], STORAGE_BITS["fp64"]
    else:
        raise TypeError(
            f"No analytical cost model for accumulator {type(acc).__name__} (the systolic "
            "simulator reports simulated cycles, which are a different quantity)"
        )
    return MatmulCost(
        m=m,
        k=k,
        n=n,
        num_macs=m * k * n,
        activation_storage_bits=operand_storage_bits(
            config.activation_format, m, k, axis=1
        ),
        weight_storage_bits=operand_storage_bits(
            config.resolved_weight_format,
            k,
            n,
            axis=0,
            block_2d=config.weight_block_2d,
        ),
        acc_adds=adds * outputs,
        acc_add_bits=add_bits * outputs,
        promotion_fp32_adds=promotions * outputs,
        acc_state_bits_per_output=state,
        random_bits=random * outputs,
    )
