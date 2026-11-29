"""Model-level numerical analysis: final-logit comparison, projection error budget, propagation.

All functions in this module operate on NumPy arrays and are independent of model loading.
Every computation is performed in float64 after an explicit upcast of the inputs, so the
metrics themselves add no more than float64 rounding to the quantities they report.

Conventions
-----------
* Logit arrays have shape ``(positions, vocab)``. Each row is one teacher-forced token position.
* ``ref`` is always the declared reference execution, ``test`` the candidate execution.
* Ties in ``argmax`` resolve to the lowest token id (``numpy.argmax`` semantics). Ties in top-k
  resolve by a stable sort, again preferring lower token ids. Both rules are deterministic.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np

from systolic_drift.dtypes import quantize_tensor
from systolic_drift.metrics import cosine_similarity, max_abs_error, relative_l2_error


def _as_logit_matrix(logits: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(logits)
    if arr.ndim != 2:
        raise ValueError(f"{name} must have shape (positions, vocab), got {arr.shape}")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} must be non-empty, got shape {arr.shape}")
    return arr.astype(np.float64, copy=False)


def _validate_logit_pair(
    ref: np.ndarray, test: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    r = _as_logit_matrix(ref, "ref logits")
    t = _as_logit_matrix(test, "test logits")
    if r.shape != t.shape:
        raise ValueError(f"Logit shape mismatch: ref {r.shape} vs test {t.shape}")
    return r, t


def log_softmax(logits: np.ndarray) -> np.ndarray:
    """Row-wise log-softmax in float64 using max subtraction and log-sum-exp."""
    z = _as_logit_matrix(logits, "logits")
    shifted = z - np.max(z, axis=1, keepdims=True)
    return shifted - np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))


def kl_divergence(ref_logits: np.ndarray, test_logits: np.ndarray) -> np.ndarray:
    """Per-position KL(P_ref || P_test) in nats, from logits.

    Numerical safeguards: probabilities come from a float64 log-softmax, so ``log P`` is finite
    for finite logits even where ``P`` underflows to zero; such positions contribute exactly
    ``0 * finite = 0``. Mathematically KL >= 0, but float64 cancellation can yield values of order
    -1e-17 when the two distributions are (nearly) identical, so results are clamped at zero.
    Non-finite logits propagate as NaN rather than being masked.
    """
    r, t = _validate_logit_pair(ref_logits, test_logits)
    logp_ref = log_softmax(r)
    logp_test = log_softmax(t)
    p_ref = np.exp(logp_ref)
    kl = np.sum(p_ref * (logp_ref - logp_test), axis=1)
    return np.where(np.isnan(kl), kl, np.maximum(kl, 0.0))


def greedy_flips(ref_logits: np.ndarray, test_logits: np.ndarray) -> np.ndarray:
    """Boolean mask of positions where ``argmax(ref) != argmax(test)``."""
    r, t = _validate_logit_pair(ref_logits, test_logits)
    return np.argmax(r, axis=1) != np.argmax(t, axis=1)


def top_k_indices(logits: np.ndarray, k: int) -> np.ndarray:
    """Return ``(positions, k)`` token ids ordered by descending logit, ties by lower id."""
    z = _as_logit_matrix(logits, "logits")
    if not (1 <= k <= z.shape[1]):
        raise ValueError(f"k must be in [1, vocab={z.shape[1]}], got {k}")
    return np.argsort(-z, axis=1, kind="stable")[:, :k]


def top_k_overlap(
    ref_logits: np.ndarray, test_logits: np.ndarray, k: int
) -> np.ndarray:
    """Per-position fraction ``|topk(ref) ∩ topk(test)| / k`` (order-insensitive set overlap)."""
    r, t = _validate_logit_pair(ref_logits, test_logits)
    ref_top = top_k_indices(r, k)
    test_top = top_k_indices(t, k)
    return np.array(
        [
            len(np.intersect1d(a, b, assume_unique=True)) / k
            for a, b in zip(ref_top, test_top)
        ],
        dtype=np.float64,
    )


def top1_top2_margin(logits: np.ndarray) -> np.ndarray:
    """Per-position ``z[top1] - z[top2]``; zero when the two leading logits tie."""
    z = _as_logit_matrix(logits, "logits")
    if z.shape[1] < 2:
        raise ValueError(f"Margin needs vocab >= 2, got {z.shape[1]}")
    top2 = np.sort(z, axis=1)[:, -2:]
    return top2[:, 1] - top2[:, 0]


def first_divergence_position(
    ref_logits: np.ndarray, test_logits: np.ndarray
) -> int | None:
    """First teacher-forced position of one sequence where greedy tokens differ, else ``None``."""
    flips = greedy_flips(ref_logits, test_logits)
    idx = np.flatnonzero(flips)
    return int(idx[0]) if idx.size else None


def propagation_ratio(
    output_deviation: float, injected_deviation: float
) -> float | None:
    """Ratio of final-logit relative L2 deviation to injected projection relative L2 deviation.

    Returns ``None`` when the injected deviation is zero (the ratio is undefined; a zero injection
    with a non-zero output deviation indicates a confounder, not amplification) or when either
    value is non-finite. Callers must report the raw numerator and denominator alongside it. The
    ratio describes one model, prompt set and intervention; it is not a universal layer property.
    """
    if not (np.isfinite(output_deviation) and np.isfinite(injected_deviation)):
        return None
    if injected_deviation == 0.0:
        return None
    return float(output_deviation / injected_deviation)


@dataclass(frozen=True)
class LogitComparison:
    """Per-position comparison of reference and test logits for one or more sequences."""

    kl: np.ndarray
    flips: np.ndarray
    top_k_overlap: np.ndarray
    ref_margin: np.ndarray
    position_rel_l2: np.ndarray
    ref_argmax: np.ndarray
    test_argmax: np.ndarray
    logit_rel_l2: float
    logit_max_abs: float
    k: int
    non_finite_count: int

    @property
    def num_positions(self) -> int:
        return int(self.kl.shape[0])

    def summary(self) -> dict[str, Any]:
        """Aggregate scalars over all positions, suitable for CSV/JSON export."""
        flip_idx = np.flatnonzero(self.flips)
        return {
            "num_positions": self.num_positions,
            "logit_rel_l2": self.logit_rel_l2,
            "logit_max_abs_error": self.logit_max_abs,
            "kl_mean": float(np.mean(self.kl)),
            "kl_max": float(np.max(self.kl)),
            "greedy_flip_count": int(self.flips.sum()),
            "greedy_flip_rate": float(self.flips.mean()),
            f"top{self.k}_overlap_mean": float(np.mean(self.top_k_overlap)),
            f"top{self.k}_overlap_min": float(np.min(self.top_k_overlap)),
            "ref_margin_min": float(np.min(self.ref_margin)),
            "ref_margin_at_flips_max": (
                float(np.max(self.ref_margin[flip_idx])) if flip_idx.size else None
            ),
            "non_finite_count": self.non_finite_count,
        }


def compare_logits(
    ref_logits: np.ndarray, test_logits: np.ndarray, k: int = 5
) -> LogitComparison:
    """Compute every final-logit metric for a pair of ``(positions, vocab)`` arrays."""
    r, t = _validate_logit_pair(ref_logits, test_logits)
    non_finite = int(np.size(t) - np.count_nonzero(np.isfinite(t)))
    non_finite += int(np.size(r) - np.count_nonzero(np.isfinite(r)))
    position_rel_l2 = np.array(
        [relative_l2_error(t[i], r[i]) for i in range(r.shape[0])]
    )
    return LogitComparison(
        kl=kl_divergence(r, t),
        flips=greedy_flips(r, t),
        top_k_overlap=top_k_overlap(r, t, k),
        ref_margin=top1_top2_margin(r),
        position_rel_l2=position_rel_l2,
        ref_argmax=np.argmax(r, axis=1),
        test_argmax=np.argmax(t, axis=1),
        logit_rel_l2=relative_l2_error(t, r),
        logit_max_abs=max_abs_error(t, r),
        k=k,
        non_finite_count=non_finite,
    )


def _tensor_triplet(pred: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    return {
        "rel_l2": relative_l2_error(pred, ref),
        "max_abs": max_abs_error(pred, ref),
        "cosine": cosine_similarity(pred, ref),
    }


def projection_error_budget(
    activation: np.ndarray,
    weight_t: np.ndarray,
    bias: np.ndarray | None,
    simulated_matmul: np.ndarray,
    original_output: np.ndarray,
    replacement_output: np.ndarray,
    input_dtype: str | None,
    quantized_reference: np.ndarray | None = None,
) -> dict[str, dict[str, float]]:
    """Decompose the numerical error at an intervened linear projection.

    Arguments are host arrays: ``activation`` ``(M, K)``, ``weight_t`` ``(K, N)``, ``bias`` ``(N,)``
    or ``None``, the raw simulator output ``simulated_matmul`` ``(M, N)`` (no bias), the module's
    original output and the replacement the model actually received (both with bias, ``(M, N)``).

    References (float64, computed here):
      * ``ref_exact``: ``A @ W^T`` on the unquantised operands (FP64 dot products; a high-precision
        reference, not a mathematically exact value).
      * ``ref_quantized``: the same product after quantising both operands once to ``input_dtype``,
        or, when ``quantized_reference`` is given (v0.4 block-scaled formats, where quantisation
        depends on block and tensor scales), that precomputed FP64 product of the quantised
        operands including their scales. Exactly one of the two must be provided.

    Returned comparisons:
      * ``injected_perturbation``: replacement vs original output. The deviation the rest of the
        model sees. Includes the backend's own rounding of the original output.
      * ``accumulation_error``: simulator vs ``ref_quantized``. Accumulator rounding and reduction
        order only, with identical quantised operands.
      * ``input_quantization_error``: ``ref_quantized`` vs ``ref_exact``. Operand quantisation only.
      * ``simulated_vs_exact``: simulator vs ``ref_exact``. Both effects combined.
      * ``backend_vs_exact``: original module output vs ``ref_exact + bias``. The baseline
        backend's own error, a floor below which injected deviations are not meaningful.
    """
    a = np.asarray(activation, dtype=np.float64)
    w = np.asarray(weight_t, dtype=np.float64)
    if a.ndim != 2 or w.ndim != 2 or a.shape[1] != w.shape[0]:
        raise ValueError(f"Incompatible activation {a.shape} and weight_t {w.shape}")
    expected = (a.shape[0], w.shape[1])
    for name, arr in (
        ("simulated_matmul", simulated_matmul),
        ("original_output", original_output),
        ("replacement_output", replacement_output),
    ):
        if np.shape(arr) != expected:
            raise ValueError(f"{name} has shape {np.shape(arr)}, expected {expected}")

    ref_exact = a @ w
    if (input_dtype is None) == (quantized_reference is None):
        raise ValueError("Provide exactly one of input_dtype and quantized_reference")
    if quantized_reference is not None:
        if np.shape(quantized_reference) != expected:
            raise ValueError(
                f"quantized_reference has shape {np.shape(quantized_reference)}, "
                f"expected {expected}"
            )
        ref_quantized = np.asarray(quantized_reference, dtype=np.float64)
    else:
        assert input_dtype is not None
        ref_quantized = quantize_tensor(a, input_dtype).astype(
            np.float64
        ) @ quantize_tensor(w, input_dtype).astype(np.float64)
    bias64 = (
        np.zeros(expected[1]) if bias is None else np.asarray(bias, dtype=np.float64)
    )
    if bias64.shape != (expected[1],):
        raise ValueError(f"bias has shape {bias64.shape}, expected ({expected[1]},)")

    return {
        "injected_perturbation": _tensor_triplet(replacement_output, original_output),
        "accumulation_error": _tensor_triplet(simulated_matmul, ref_quantized),
        "input_quantization_error": _tensor_triplet(ref_quantized, ref_exact),
        "simulated_vs_exact": _tensor_triplet(simulated_matmul, ref_exact),
        "backend_vs_exact": _tensor_triplet(original_output, ref_exact + bias64),
    }


def activation_profile(activation: np.ndarray) -> dict[str, float]:
    """RMS, max-abs and crest factor of a captured activation (continuity with the v0.1 report)."""
    a = np.asarray(activation, dtype=np.float64)
    rms = float(np.sqrt(np.mean(np.square(a))))
    max_abs = float(np.max(np.abs(a)))
    return {
        "rms": rms,
        "max_abs": max_abs,
        "crest_factor": max_abs / rms if rms > 0 else 0.0,
    }
