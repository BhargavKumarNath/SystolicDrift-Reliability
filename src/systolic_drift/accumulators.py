"""Vectorised accumulator models for ``C = A @ B`` along K (v0.4 Core).

These models sum the products of already-quantised operands in a declared order with declared
rounding. They are vectorised over the ``(M, N)`` outputs and iterate over K, so they are much
faster than the cycle-stepped :class:`~systolic_drift.simulator.SystolicArraySimulator`, but they
model arithmetic only: no dataflow, no cycles. Their statistics are analytical operation counts,
never simulated cycles or measured time.

Hopper-inspired FP8 accumulation (paper-derived emulator)
--------------------------------------------------------
Source: DeepSeek-AI, DeepSeek-V3 Technical Report (arXiv:2412.19437), Sections 3.3.2 and 3.5.2.
The report states that on H800 (Hopper) Tensor Cores, "after aligning 32 mantissa products by
right-shifting based on the maximum exponent, the Tensor Core only uses the highest 14 bits of
each mantissa product for addition, and truncates bits exceeding this range. The accumulation of
addition results into registers also employs 14-bit precision", and that promoting partial
results to FP32 CUDA-core registers every ``N_C = 128`` elements (4 WGMMAs) mitigates it.

The model implemented by :func:`hopper_inspired_matmul`, per output element:

1. Products ``p_k = a_k * b_k`` are formed exactly (float64; exact for float32 operands).
2. K is split into alignment groups of ``group_size`` products (32 in the report). Within a group
   ``e_max = floor(log2(max |p_k|))`` and each product is truncated to a multiple of
   ``2**(e_max - product_bits + 1)``, i.e. ``product_bits`` bits counted from the leading bit of the
   largest product. ``truncation`` is ``"toward_zero"`` (sign-magnitude truncation, the default)
   or ``"floor"`` (two's-complement arithmetic shift). The report says only "truncates".
3. The truncated group sum ``S`` is exact. The running Tensor-Core accumulator becomes
   ``acc = trunc(acc + S)`` keeping ``accumulator_bits`` significant bits (same truncation mode).
   With ``align_accumulator=True`` the accumulator also takes part in step 2's alignment (it is
   then truncated to the group grid first); the report does not say whether it does.
4. Every ``promotion_interval`` products (``N_C``) the accumulator is added to an FP32 outer
   accumulator with IEEE round-to-nearest-even and reset to zero. ``promotion_interval=None``
   means no promotion inside K (``N_C = infinity``): one transfer at the end.
   When ``N_C < group_size`` the alignment group is shortened to ``N_C`` (a group never straddles a
   promotion); this deviates from the 32-product hardware group and is reported in the stats.

Not modelled: the inner accumulator's range and overflow (no width beyond its precision is
published), exponent-field versus leading-bit alignment of products (we align on the value's
leading bit), subnormal handling inside the Tensor Core, and any scale multiplication at
promotion (per-tensor scales are applied once to the output by the caller). This is a numerical
emulator of a published description, not a bit-exact model of Hopper silicon; it has not been
validated against hardware or vendor reference vectors.

Sequential accumulation with rounding and compensation policies
--------------------------------------------------------------
:func:`sequential_matmul` sums products in plain K order (optionally in fixed-size K chunks whose
partial sums are then summed in K order), rounding in ``acc_dtype`` after every multiply and every
add, exactly like :func:`systolic_drift.dtypes.mac_step` with ``fma=False``. With
``rounding="rne"`` and no compensation it reproduces the output-stationary systolic schedules
bit for bit (sequential: ``M-N-K``; chunked: ``K-M-N``/``K-N-M`` with the same K tile).

* ``rounding="stochastic"`` (BF16 only): each rounding from the float32 intermediate to BF16 adds
  16 uniformly random bits below the BF16 LSB of the float32 magnitude and truncates, so it rounds
  up with probability proportional to the discarded fraction. Random bits come from NumPy PCG64
  seeded with ``seed``; results are deterministic for a fixed seed and call sequence and change
  with the seed. Cost: 16 random bits per rounding, 2 roundings per MAC.
* ``compensation="kahan"``: Kahan compensated summation with the compensation term held in
  ``acc_dtype``. Cost: one extra accumulator register per output and 4 additions per MAC instead
  of 1 (the product is still rounded to ``acc_dtype`` first).
"""

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from systolic_drift.dtypes import get_acc_caster, normalize_dtype_name

TruncationMode = Literal["toward_zero", "floor"]
RoundingMode = Literal["rne", "stochastic"]
CompensationMode = Literal["none", "kahan"]


@dataclass(frozen=True)
class AccumulatorResult:
    """Accumulated ``(M, N)`` output (float64 container) and analytical operation counts."""

    output: np.ndarray
    stats: dict[str, Any]


def _check_operands(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(a)
    b = np.asarray(b)
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(f"Expected 2D matrices, got shapes {a.shape} and {b.shape}")
    if a.shape[1] != b.shape[0]:
        raise ValueError(f"Incompatible shapes for matmul: {a.shape} and {b.shape}")
    if a.shape[1] == 0:
        raise ValueError("K must be positive")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("Accumulator models require finite operands")
    return a.astype(np.float64), b.astype(np.float64)


# --------------------------------------------------------------------------------------------
# Hopper-inspired FP8 accumulation
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class HopperAccumulatorConfig:
    """Parameters of the paper-derived Hopper-inspired accumulator (see module docstring)."""

    product_bits: int = 14
    accumulator_bits: int = 14
    group_size: int = 32
    promotion_interval: int | None = 128
    truncation: TruncationMode = "toward_zero"
    align_accumulator: bool = False

    def validate(self) -> None:
        for name in ("product_bits", "accumulator_bits", "group_size"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise ValueError(f"{name} must be a positive int, got {v!r}")
        if self.product_bits > 52 or self.accumulator_bits > 52:
            raise ValueError("product_bits and accumulator_bits must be <= 52")
        nc = self.promotion_interval
        if nc is not None:
            if isinstance(nc, bool) or not isinstance(nc, int) or nc < 1:
                raise ValueError(
                    f"promotion_interval must be a positive int or None, got {nc!r}"
                )
            if nc % self.group_size and self.group_size % nc:
                raise ValueError(
                    f"promotion_interval ({nc}) and group_size ({self.group_size}) must divide "
                    "one another so alignment groups never straddle a promotion"
                )
        if self.truncation not in ("toward_zero", "floor"):
            raise ValueError(f"Unsupported truncation '{self.truncation}'")

    @property
    def effective_group_size(self) -> int:
        nc = self.promotion_interval
        return self.group_size if nc is None else min(self.group_size, nc)


def _truncate(x: np.ndarray, quantum: np.ndarray, mode: TruncationMode) -> np.ndarray:
    """Truncate ``x`` to a multiple of ``quantum`` (powers of two, so the scaling is exact)."""
    scaled = x / quantum
    t = np.trunc(scaled) if mode == "toward_zero" else np.floor(scaled)
    return t * quantum


def _leading_exponent(x: np.ndarray) -> np.ndarray:
    """``floor(log2|x|)`` exactly (via frexp); 0 where ``x == 0`` (callers mask zeros)."""
    _, e = np.frexp(np.where(x == 0, 1.0, x))
    return e - 1


def _truncate_significant(x: np.ndarray, bits: int, mode: TruncationMode) -> np.ndarray:
    """Keep ``bits`` significant bits of ``x`` relative to its own leading bit."""
    quantum = np.ldexp(1.0, _leading_exponent(x) - bits + 1)
    return np.where(x == 0, 0.0, _truncate(x, quantum, mode))


def hopper_inspired_matmul(
    a: np.ndarray, b: np.ndarray, config: HopperAccumulatorConfig
) -> AccumulatorResult:
    """Emulate Hopper-inspired FP8 Tensor-Core accumulation of ``a @ b`` (see module docstring).

    ``a`` and ``b`` hold the (already quantised) operand values. The output is float32-valued
    (the FP32 outer accumulator) in a float64 container.
    """
    config.validate()
    a64, b64 = _check_operands(a, b)
    m, k = a64.shape
    n = b64.shape[1]
    g = config.effective_group_size
    nc = config.promotion_interval
    mode = config.truncation

    outer = np.zeros((m, n), dtype=np.float32)
    acc = np.zeros((m, n), dtype=np.float64)
    since_promotion = 0
    promotions_per_output = 0

    for ks in range(0, k, g):
        ke = min(ks + g, k)
        prods = a64[:, ks:ke, None] * b64[None, ks:ke, :]  # (M, G, N), exact
        amax = np.max(np.abs(prods), axis=1)
        if config.align_accumulator:
            amax = np.maximum(amax, np.abs(acc))
        quantum = np.ldexp(1.0, _leading_exponent(amax) - config.product_bits + 1)
        quantum = np.where(amax == 0, 1.0, quantum)
        group_sum = np.sum(_truncate(prods, quantum[:, None, :], mode), axis=1)
        if config.align_accumulator:
            acc = _truncate(acc, quantum, mode)
        acc = _truncate_significant(acc + group_sum, config.accumulator_bits, mode)

        since_promotion += ke - ks
        if nc is not None and since_promotion >= nc:
            outer = (outer + acc.astype(np.float32)).astype(np.float32)
            acc = np.zeros_like(acc)
            since_promotion = 0
            promotions_per_output += 1

    if nc is None or since_promotion > 0:
        outer = (outer + acc.astype(np.float32)).astype(np.float32)
        promotions_per_output += 1

    num_groups = -(-k // g)
    stats = {
        "num_macs": m * k * n,
        "alignment_groups": m * n * num_groups,
        "effective_group_size": g,
        "promotions": m * n * promotions_per_output,
        "promotion_fp32_adds": m * n * promotions_per_output,
        "accumulator_model": "hopper_inspired",
    }
    return AccumulatorResult(outer.astype(np.float64), stats)


# --------------------------------------------------------------------------------------------
# Sequential accumulation: RNE, stochastic rounding, Kahan compensation
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SequentialAccumulatorConfig:
    """Plain K-order accumulation in ``acc_dtype`` with a rounding and compensation policy."""

    acc_dtype: str = "bf16"
    rounding: RoundingMode = "rne"
    compensation: CompensationMode = "none"
    chunk_size: int | None = None
    seed: int = 0

    def validate(self) -> None:
        acc = normalize_dtype_name(self.acc_dtype)
        get_acc_caster(acc)  # raises for unsupported accumulators
        if acc == "fp64":
            raise ValueError(
                "sequential accumulation models fp32/fp16/bf16 accumulators"
            )
        if self.rounding not in ("rne", "stochastic"):
            raise ValueError(f"Unsupported rounding '{self.rounding}'")
        if self.rounding == "stochastic" and acc != "bf16":
            raise ValueError(
                "stochastic rounding is implemented for bf16 accumulators only"
            )
        if self.compensation not in ("none", "kahan"):
            raise ValueError(f"Unsupported compensation '{self.compensation}'")
        cs = self.chunk_size
        if cs is not None and (
            isinstance(cs, bool) or not isinstance(cs, int) or cs < 1
        ):
            raise ValueError(f"chunk_size must be a positive int or None, got {cs!r}")


def stochastic_round_to_bf16(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Round float32 values to BF16 stochastically (16 random bits per value), float32 out.

    Adds a uniform integer in ``[0, 2**16)`` to the float32 bit pattern and clears the low 16
    bits. On the sign-magnitude encoding this rounds the magnitude up with probability
    ``discarded / 2**16``. Values exactly representable in BF16 are unchanged. NaN and Inf are
    passed through; finite values near the BF16 maximum may round up to Inf.
    """
    f32 = np.asarray(x, dtype=np.float32)
    u = f32.view(np.uint32)
    noise = rng.integers(0, 1 << 16, size=f32.shape, dtype=np.uint32)
    rounded = ((u + noise) & np.uint32(0xFFFF0000)).view(np.float32)
    return np.where(np.isfinite(f32), rounded, f32).astype(np.float32)


def sequential_matmul(
    a: np.ndarray, b: np.ndarray, config: SequentialAccumulatorConfig
) -> AccumulatorResult:
    """Accumulate ``a @ b`` in K order with the configured rounding/compensation policy."""
    config.validate()
    _check_operands(a, b)
    a32 = np.asarray(a, dtype=np.float32)
    b32 = np.asarray(b, dtype=np.float32)
    m, k = a32.shape
    n = b32.shape[1]
    rne = get_acc_caster(normalize_dtype_name(config.acc_dtype))
    rng = np.random.default_rng(config.seed)
    stochastic = config.rounding == "stochastic"

    def cast(x: np.ndarray) -> np.ndarray:
        return stochastic_round_to_bf16(x, rng) if stochastic else rne(x)

    kahan = config.compensation == "kahan"
    zeros = np.zeros((m, n), dtype=np.float32)

    def reduce(terms: Any) -> np.ndarray:
        acc = zeros.copy()
        comp = zeros.copy()
        for term in terms:
            if kahan:
                y = cast(term - comp)
                t = cast(acc + y)
                comp = cast(cast(t - acc) - y)
                acc = t
            else:
                acc = cast(acc + term)
        return acc

    def products(ks: int, ke: int) -> Any:
        for kk in range(ks, ke):
            yield cast(np.multiply.outer(a32[:, kk], b32[kk, :]).astype(np.float32))

    cs = config.chunk_size
    if cs is None or cs >= k:
        out = reduce(products(0, k))
        num_chunks = 1
    else:
        partials = [reduce(products(ks, min(ks + cs, k))) for ks in range(0, k, cs)]
        out = reduce(iter(partials))
        num_chunks = len(partials)

    adds_per_mac = 4 if kahan else 1
    roundings = m * n * (2 * k + (num_chunks if num_chunks > 1 else 0))
    if kahan:
        roundings = m * n * (5 * k + 4 * (num_chunks if num_chunks > 1 else 0))
    stats = {
        "num_macs": m * k * n,
        "chunks_per_output": num_chunks,
        "adds_per_mac": adds_per_mac,
        "extra_accumulator_registers_per_output": 1 if kahan else 0,
        "random_bits": 16 * roundings if config.rounding == "stochastic" else 0,
        "accumulator_model": "sequential",
    }
    return AccumulatorResult(out.astype(np.float64), stats)


def fp64_matmul(a: np.ndarray, b: np.ndarray) -> AccumulatorResult:
    """High-precision accumulation: FP64 BLAS matmul (a reference, not mathematically exact)."""
    a64, b64 = _check_operands(a, b)
    m, k = a64.shape
    n = b64.shape[1]
    return AccumulatorResult(
        a64 @ b64, {"num_macs": m * k * n, "accumulator_model": "fp64"}
    )
