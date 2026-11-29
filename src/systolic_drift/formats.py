"""Block-scaled and per-tensor-scaled low-precision operand formats (v0.4 Core).

Every format here maps a real tensor ``x`` to a :class:`QuantizedOperand` whose dequantised value is
``values * global_scale``. ``values`` already contains the element times its block scale, and is
exactly representable in float32 for every format below (an element has at most 4 significant
bits and a block scale is a power of two or an E4M3 number, so their product has at most 7
significant bits). ``global_scale`` is a single float32 per tensor (1.0 when the format has none).
A GEMM on two such operands is therefore
``C = global_scale_a * global_scale_b * sum_k values_a[:, k] * values_b[k, :]``, and an accumulator
model only ever sums exact products of ``values``.

Formats and their sources
-------------------------
``mxfp4``, ``mxfp8_e4m3``, ``mxfp8_e5m2`` follow the OCP Microscaling Formats (MX) Specification
v1.0 (Sep 2023): blocks of k = 32 elements along the reduction axis (Table 1), one E8M0 scale per
block (Section 5.4.1: bias 127, exponents -127..127, 0xFF is NaN, no zero or Inf), elements E2M1
(Section 5.3.3) or OCP FP8 E4M3/E5M2 (Section 5.3.1). Conversion follows Section 6.3: ``X`` is the
largest power of two <= max|V_i| divided by the largest power of two representable in the
element type (2**2 for E2M1, 2**8 for E4M3, 2**15 for E5M2), and ``P_i = V_i / X`` is rounded
roundTiesToEven with normal numbers above the element maximum clamped to it, sign preserved.
The specification leaves these cases open; the choices made here are:

* All-zero block: ``X = 2**-127`` (the smallest E8M0 value); every element encodes zero.
* Shared exponent outside -127..127 (only reachable from float32 subnormals): clamped into range.
* Any NaN or Inf in a block: ``X = NaN`` and every value of the block is NaN (Section 5.1 defines
  ``X = NaN`` as making the whole block NaN).
* Blocks are formed along the reduction axis and a partial last block is zero-padded
  (Section 6.2 assumes padding to a multiple of k).

``nvfp4`` follows the NVIDIA Transformer Engine NVFP4 recipe page (TE 2.21): E2M1 elements, one
FP8 E4M3 scale per 16 consecutive elements, and an FP32 per-tensor scale, with
``x = x_e2m1 * s_block * s_global``, ``s_global = global_amax / (448 * 6)`` and
``s_block = (block_amax / 6) / s_global`` stored in E4M3. The page does not state the element
quantisation rule, the E4M3 rounding of ``s_block``, or zero handling; the choices made here are:

* ``s_block`` is rounded to E4M3 with roundTiesToEven and saturation (it cannot exceed 448 by
  construction). A block whose scale underflows to zero, or whose amax is zero, encodes zeros.
* Elements are ``x / (s_block * s_global)`` computed in float32, then rounded to E2M1 with
  roundTiesToEven and saturation at 6 (the same E2M1 conversion as MX).
* ``global_amax == 0``: ``s_global = 1`` and every element is zero.
* ``block_2d=True`` uses 16x16 blocks (TE's default for weights); otherwise 1x16 along the
  reduction axis (TE's activation layout). Stochastic rounding and the random Hadamard transform
  (gradient-only in TE) are not modelled.

``fp8_e4m3_tensor`` is FP8 E4M3 with one float32 per-tensor scale ``s = amax / 448`` (the usual
"scale the max to the FP8 max" recipe), elements ``e4m3(x / s)`` saturating. This is the operand
format of a Hopper per-tensor-scaled FP8 GEMM, where the scales are applied once to the output.

``fp32``, ``bf16``, ``fp16``, ``fp8_e4m3``, ``fp8_e5m2`` are the existing unscaled element-wise
roundings of :func:`systolic_drift.dtypes.quantize_tensor` (``fp8_*`` saturating, no scale).

These are software emulations of the stated rules. They are not validated against any hardware
implementation, and bit-exact agreement with a particular library or accelerator is not claimed.
"""

from dataclasses import dataclass

import numpy as np

from systolic_drift.dtypes import (
    quantize_tensor,
    round_to_fp8_e4m3,
    round_to_fp8_e5m2,
)

E2M1_MAX = 6.0
E4M3_MAX = 448.0
E5M2_MAX = 57344.0
E8M0_BIAS = 127
E8M0_MIN_EXP = -127
E8M0_MAX_EXP = 127
E8M0_NAN_CODE = 0xFF

# Magnitudes of the 8 non-negative E2M1 encodings, indexed by the 3-bit code (E E M).
E2M1_VALUES = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)

MX_BLOCK_SIZE = 32
NVFP4_BLOCK_SIZE = 16

# Exponent of the largest power of two representable in each MX element type (Section 6.3).
_MX_ELEMENT_EMAX = {"mxfp4": 2, "mxfp8_e4m3": 8, "mxfp8_e5m2": 15}
ELEMENTWISE_FORMATS = ("fp32", "bf16", "fp16", "fp8_e4m3", "fp8_e5m2")
BLOCK_FORMATS = ("mxfp4", "mxfp8_e4m3", "mxfp8_e5m2", "nvfp4")
SUPPORTED_OPERAND_FORMATS = (*ELEMENTWISE_FORMATS, "fp8_e4m3_tensor", *BLOCK_FORMATS)


# --------------------------------------------------------------------------------------------
# Scalar element and scale codecs
# --------------------------------------------------------------------------------------------


def encode_e2m1(x: np.ndarray) -> np.ndarray:
    """Round to E2M1 (roundTiesToEven, saturate at +-6) and return 4-bit codes ``S E E M``.

    NaN has no E2M1 encoding (OCP MX 5.3.3); NaN inputs raise ``ValueError``. Use
    :func:`round_to_e2m1` for a float result that propagates NaN instead.
    """
    a = np.asarray(x, dtype=np.float64)
    if np.isnan(a).any():
        raise ValueError("E2M1 has no NaN encoding")
    mag = np.minimum(
        np.abs(a), E2M1_MAX
    )  # saturation (also maps Inf to the max normal)
    hi = np.clip(np.searchsorted(E2M1_VALUES, mag, side="left"), 0, 7)
    lo = np.maximum(hi - 1, 0)
    d_lo = mag - E2M1_VALUES[lo]
    d_hi = E2M1_VALUES[hi] - mag
    tie_pick = np.where(
        lo % 2 == 0, lo, hi
    )  # ties go to the even code (even mantissa LSB)
    code = np.where(d_hi < d_lo, hi, np.where(d_lo < d_hi, lo, tie_pick))
    code = np.where(E2M1_VALUES[hi] == mag, hi, code)
    sign = np.signbit(a).astype(np.uint8)
    return (sign << np.uint8(3)) | code.astype(np.uint8)


def decode_e2m1(codes: np.ndarray) -> np.ndarray:
    """Decode 4-bit E2M1 codes to float32 values (code 0b1000 is -0.0)."""
    c = np.asarray(codes, dtype=np.uint8)
    if np.any(c > 0xF):
        raise ValueError("E2M1 codes are 4-bit (0..15)")
    mag = E2M1_VALUES[c & np.uint8(0x7)]
    return np.where(c & np.uint8(0x8), -mag, mag).astype(np.float32)


def round_to_e2m1(x: np.ndarray) -> np.ndarray:
    """Round to the nearest E2M1 value (ties to even, saturating), float32 out, NaN propagated."""
    a = np.asarray(x, dtype=np.float64)
    nan = np.isnan(a)
    out = decode_e2m1(encode_e2m1(np.where(nan, 0.0, a)))
    return np.where(nan, np.float32(np.nan), out).astype(np.float32)


def encode_e8m0(exponent: np.ndarray) -> np.ndarray:
    """Biased E8M0 code for an integer exponent in -127..127; NaN exponents map to 0xFF."""
    e = np.asarray(exponent, dtype=np.float64)
    nan = np.isnan(e)
    finite = np.where(nan, 0.0, e)
    if np.any((finite < E8M0_MIN_EXP) | (finite > E8M0_MAX_EXP)) or np.any(
        finite != np.round(finite)
    ):
        raise ValueError("E8M0 exponents must be integers in [-127, 127]")
    codes = (finite + E8M0_BIAS).astype(np.uint8)
    return np.where(nan, np.uint8(E8M0_NAN_CODE), codes)


def decode_e8m0(codes: np.ndarray) -> np.ndarray:
    """Decode E8M0 codes to float64 scales ``2**(code - 127)``; 0xFF decodes to NaN."""
    c = np.asarray(codes, dtype=np.uint8).astype(np.int64)
    scale = np.ldexp(1.0, c - E8M0_BIAS)
    return np.where(c == E8M0_NAN_CODE, np.nan, scale)


# --------------------------------------------------------------------------------------------
# Block geometry helpers
# --------------------------------------------------------------------------------------------


def _pad_to_multiple(x: np.ndarray, axis: int, block: int) -> np.ndarray:
    pad = (-x.shape[axis]) % block
    if pad == 0:
        return x
    widths = [(0, 0)] * x.ndim
    widths[axis] = (0, pad)
    return np.pad(x, widths)


def _block_amax_1d(x: np.ndarray, block: int) -> np.ndarray:
    """Per-block max|x| along the last axis, broadcast back to ``x.shape`` (x pre-padded)."""
    blocks = x.reshape(*x.shape[:-1], x.shape[-1] // block, block)
    amax = np.max(np.abs(blocks), axis=-1, keepdims=True)
    return np.broadcast_to(amax, blocks.shape).reshape(x.shape)


def _block_has_nonfinite_1d(x: np.ndarray, block: int) -> np.ndarray:
    blocks = x.reshape(*x.shape[:-1], x.shape[-1] // block, block)
    bad = np.any(~np.isfinite(blocks), axis=-1, keepdims=True)
    return np.broadcast_to(bad, blocks.shape).reshape(x.shape)


def _block_amax_2d(x: np.ndarray, block: int) -> np.ndarray:
    """Per-(block x block) max|x| of a 2-D array (pre-padded), broadcast back to ``x.shape``."""
    r, c = x.shape
    tiles = np.abs(x).reshape(r // block, block, c // block, block)
    amax = np.max(tiles, axis=(1, 3), keepdims=True)
    return np.broadcast_to(amax, tiles.shape).reshape(x.shape)


# --------------------------------------------------------------------------------------------
# Quantised operand container
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class QuantizedOperand:
    """A tensor in a low-precision format, ready to be multiplied by an accumulator model.

    ``values``: float32, same shape as the input; element value times its block scale (exact).
    ``global_scale``: per-tensor float32 scale (1.0 when the format has none).
    ``block_scales``: decoded block scale broadcast to ``values.shape`` (``None`` if unscaled).
    ``saturated``: number of elements whose scaled magnitude exceeded the element format's
    maximum before rounding and was clamped to it (a diagnostic; 0 for element-wise formats).
    """

    format: str
    values: np.ndarray
    global_scale: float
    block_scales: np.ndarray | None
    block_shape: tuple[int, ...] | None
    axis: int
    saturated: int = 0

    def dequantized(self) -> np.ndarray:
        """``values * global_scale`` in float64 (the real number the encoding represents)."""
        return self.values.astype(np.float64) * float(self.global_scale)


# --------------------------------------------------------------------------------------------
# Format quantisers
# --------------------------------------------------------------------------------------------


def _quantize_mx(
    x: np.ndarray, fmt: str, axis: int, block_size: int
) -> QuantizedOperand:
    emax = _MX_ELEMENT_EMAX[fmt]
    k = block_size
    moved = np.moveaxis(np.asarray(x, dtype=np.float32), axis, -1)
    n = moved.shape[-1]
    padded = _pad_to_multiple(moved, -1, k).astype(np.float64)

    amax = _block_amax_1d(padded, k)
    bad = _block_has_nonfinite_1d(padded, k)
    _, exp = np.frexp(np.where(bad | (amax == 0), 1.0, amax))
    shared = np.clip(exp - 1 - emax, E8M0_MIN_EXP, E8M0_MAX_EXP).astype(np.float64)
    shared = np.where(amax == 0, float(E8M0_MIN_EXP), shared)
    scale = np.where(bad, np.nan, np.ldexp(1.0, shared.astype(np.int64)))

    scaled = np.where(bad, 0.0, padded / np.where(bad, 1.0, scale))
    elem_max = {"mxfp4": E2M1_MAX, "mxfp8_e4m3": E4M3_MAX, "mxfp8_e5m2": E5M2_MAX}[fmt]
    saturated = int(np.count_nonzero(np.abs(scaled) > elem_max))
    if fmt == "mxfp4":
        elems = round_to_e2m1(scaled).astype(np.float64)
    elif fmt == "mxfp8_e4m3":
        elems = round_to_fp8_e4m3(scaled.astype(np.float32), saturate=True)
    else:
        elems = round_to_fp8_e5m2(scaled.astype(np.float32), saturate=True)
    values = np.where(bad, np.nan, elems.astype(np.float64) * np.where(bad, 1.0, scale))

    values = np.moveaxis(values[..., :n].astype(np.float32), -1, axis)
    scales = np.moveaxis(scale[..., :n], -1, axis)
    block_shape = [1] * values.ndim
    block_shape[axis] = k
    return QuantizedOperand(
        fmt, values, 1.0, scales, tuple(block_shape), axis, saturated
    )


def _quantize_nvfp4(
    x: np.ndarray, axis: int, block_2d: bool, block_size: int
) -> QuantizedOperand:
    b = block_size
    x32 = np.asarray(x, dtype=np.float32)
    if not np.all(np.isfinite(x32)):
        raise ValueError(
            "nvfp4: non-finite inputs are not supported (behaviour unspecified)"
        )
    if block_2d and x32.ndim != 2:
        raise ValueError(f"nvfp4 2D scaling needs a 2-D tensor, got shape {x32.shape}")

    global_amax = np.float32(np.max(np.abs(x32))) if x32.size else np.float32(0)
    s_global = np.float32(global_amax / np.float32(E4M3_MAX * E2M1_MAX))
    if global_amax == 0 or s_global == 0:
        zeros = np.zeros_like(x32)
        return QuantizedOperand("nvfp4", zeros, 1.0, zeros.copy(), None, axis)

    moved = np.moveaxis(x32, axis, -1)
    n_last = moved.shape[-1]
    padded = _pad_to_multiple(moved, -1, b)
    n_first = padded.shape[0]
    if block_2d:
        padded = _pad_to_multiple(padded, 0, b)
        amax = _block_amax_2d(padded, b).astype(np.float32)
        block_shape: tuple[int, ...] = (b, b)
    else:
        amax = _block_amax_1d(padded, b).astype(np.float32)
        block_shape = tuple(b if i == axis % x32.ndim else 1 for i in range(x32.ndim))

    s_block = round_to_fp8_e4m3((amax / np.float32(E2M1_MAX)) / s_global, saturate=True)
    denom = (s_block * s_global).astype(np.float32)
    safe = denom > 0
    scaled = np.where(safe, padded / np.where(safe, denom, np.float32(1)), 0)
    saturated = int(np.count_nonzero(np.abs(scaled.astype(np.float32)) > E2M1_MAX))
    elems = round_to_e2m1(scaled.astype(np.float32))
    values = (elems * s_block).astype(np.float32)

    if block_2d:
        values, s_block = values[:n_first], s_block[:n_first]
    values = np.moveaxis(values[..., :n_last], -1, axis)
    scales = np.moveaxis(s_block[..., :n_last], -1, axis).astype(np.float64)
    return QuantizedOperand(
        "nvfp4", values, float(s_global), scales, block_shape, axis, saturated
    )


def _quantize_fp8_tensor(x: np.ndarray, axis: int) -> QuantizedOperand:
    x32 = np.asarray(x, dtype=np.float32)
    if not np.all(np.isfinite(x32)):
        raise ValueError("fp8_e4m3_tensor: non-finite inputs are not supported")
    amax = np.float32(np.max(np.abs(x32))) if x32.size else np.float32(0)
    s = np.float32(amax / np.float32(E4M3_MAX)) if amax > 0 else np.float32(1)
    if s == 0:
        s = np.float32(1)
    scaled = (x32 / s).astype(np.float32)
    saturated = int(np.count_nonzero(np.abs(scaled) > E4M3_MAX))
    values = round_to_fp8_e4m3(scaled, saturate=True)
    return QuantizedOperand(
        "fp8_e4m3_tensor", values, float(s), None, None, axis, saturated
    )


def quantize_operand(
    x: np.ndarray,
    fmt: str,
    axis: int,
    block_2d: bool = False,
    block_size: int | None = None,
) -> QuantizedOperand:
    """Quantise ``x`` to ``fmt`` with blocks formed along ``axis`` (the GEMM reduction axis).

    ``block_2d`` is only valid for ``nvfp4`` (16x16 blocks, TE's default weight layout).
    ``block_size`` overrides the specified block size (32 for MX, 16 for NVFP4) for controlled
    block-size studies. Any other value is **not** the standard format: the result keeps the
    element and scale encodings but is a research variant, and callers must label it as such
    (see :func:`is_standard_block_size`).
    """
    arr = np.asarray(x)
    if arr.ndim == 0:
        raise ValueError("quantize_operand needs at least a 1-D array")
    if not -arr.ndim <= axis < arr.ndim:
        raise ValueError(f"axis {axis} out of range for shape {arr.shape}")
    axis = axis % arr.ndim
    if block_2d and fmt != "nvfp4":
        raise ValueError(f"block_2d is only defined for nvfp4, not '{fmt}'")
    if block_size is not None:
        if fmt not in BLOCK_FORMATS:
            raise ValueError(
                f"block_size only applies to block formats {BLOCK_FORMATS}"
            )
        if (
            isinstance(block_size, bool)
            or not isinstance(block_size, int)
            or block_size < 1
        ):
            raise ValueError(f"block_size must be a positive int, got {block_size!r}")
    if fmt in _MX_ELEMENT_EMAX:
        return _quantize_mx(arr, fmt, axis, block_size or MX_BLOCK_SIZE)
    if fmt == "nvfp4":
        return _quantize_nvfp4(arr, axis, block_2d, block_size or NVFP4_BLOCK_SIZE)
    if fmt == "fp8_e4m3_tensor":
        return _quantize_fp8_tensor(arr, axis)
    if fmt in ELEMENTWISE_FORMATS:
        values = quantize_tensor(np.asarray(arr, dtype=np.float32), fmt).astype(
            np.float32
        )
        return QuantizedOperand(fmt, values, 1.0, None, None, axis)
    raise ValueError(
        f"Unsupported operand format '{fmt}'; supported: {SUPPORTED_OPERAND_FORMATS}"
    )


def standard_block_size(fmt: str) -> int | None:
    """The block size a format's specification defines (``None`` for unblocked formats)."""
    if fmt in _MX_ELEMENT_EMAX:
        return MX_BLOCK_SIZE
    if fmt == "nvfp4":
        return NVFP4_BLOCK_SIZE
    return None


def is_standard_block_size(fmt: str, block_size: int | None) -> bool:
    """True when ``block_size`` is ``None`` or equals the format's specified block size."""
    return block_size is None or block_size == standard_block_size(fmt)
