"""Execution-context invariance analysis (v0.3): NumPy only, independent of model loading.

Terminology (kept distinct in every result and report)
------------------------------------------------------
* **Run-to-run determinism**: repeating one execution context with identical inputs and
  configuration gives bitwise-identical results.
* **Batch invariance**: a request's result is bitwise identical when only the batch size, the
  request's slot or the other requests in the batch change.
* **Execution-path invariance**: a request's result is bitwise identical under another declared
  execution change (padding, explicit attention mask, chunked prefill, KV-cache path). Each
  comparison names the single dimension it varies.

Invariance is a bitwise property. Magnitudes (KL, logit error, flips) quantify how large a
difference is when it exists; they are reported only alongside the bitwise result.

Operation attribution
---------------------
Given two traces of one request (baseline and candidate context) and an operation graph, each
operation is classified by comparing its captured inputs and outputs bitwise:

* ``invariant``: inputs equal, outputs equal.
* ``source``: inputs equal, outputs differ. The operation itself produced a context-dependent
  result for identical inputs (on the measured backend). Hypotheses about *why* (kernel
  selection, reduction split, vectorisation) are not established by this classification.
* ``propagated``: inputs differ and outputs differ.
* ``absorbed``: inputs differ, outputs equal (rounding absorbed the difference).
"""

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from systolic_drift.model_metrics import compare_logits, first_divergence_position

OP_CLASSES = ("invariant", "source", "propagated", "absorbed")


def array_digest(arr: np.ndarray) -> str:
    """SHA-256 of an array's dtype, shape and raw bytes (C order): equal digests imply bitwise
    equality of the values (barring hash collisions)."""
    a = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode())
    h.update(str(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def max_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    """``max |a - b|`` in float64; ``inf`` on shape mismatch; NaN-aware (NaN vs NaN at the same
    place counts as equal, NaN vs a number counts as ``inf``)."""
    if a.shape != b.shape:
        return float("inf")
    if a.size == 0:
        return 0.0
    x, y = a.astype(np.float64), b.astype(np.float64)
    both_nan = np.isnan(x) & np.isnan(y)
    one_nan = np.isnan(x) ^ np.isnan(y)
    if one_nan.any():
        return float("inf")
    d = np.abs(np.where(both_nan, 0.0, x - y))
    return float(np.max(d))


def bitwise_equal(a: np.ndarray, b: np.ndarray) -> bool:
    """Bitwise equality of values (``-0.0 == 0.0`` is treated as different; NaN payloads compared
    as bytes)."""
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def run_to_run_check(runs: Sequence[np.ndarray]) -> dict[str, Any]:
    """Compare repeated executions of one context against the first run."""
    if len(runs) < 2:
        raise ValueError(f"Run-to-run check needs >= 2 runs, got {len(runs)}")
    first = runs[0]
    diffs = [max_abs_diff(first, r) for r in runs[1:]]
    equal = [bitwise_equal(first, r) for r in runs[1:]]
    return {
        "num_runs": len(runs),
        "bitwise_deterministic": all(equal),
        "max_abs_diff": max(diffs),
    }


def compare_request(
    ref_logits: np.ndarray, test_logits: np.ndarray, top_k: int = 5
) -> dict[str, Any]:
    """Bitwise and magnitude comparison of one request's ``(T, V)`` logits in two contexts."""
    if ref_logits.shape != test_logits.shape:
        raise ValueError(
            f"Logit shape mismatch: baseline {ref_logits.shape} vs candidate {test_logits.shape}"
        )
    row_equal = [
        bitwise_equal(ref_logits[t], test_logits[t]) for t in range(ref_logits.shape[0])
    ]
    cmp = compare_logits(ref_logits, test_logits, k=top_k)
    differing = [t for t, eq in enumerate(row_equal) if not eq]
    return {
        "bitwise_equal": not differing,
        "positions_differing": len(differing),
        "first_differing_position": differing[0] if differing else None,
        "first_greedy_divergence_position": first_divergence_position(
            ref_logits, test_logits
        ),
        **cmp.summary(),
        "per_position": {
            "kl": cmp.kl,
            "logit_rel_l2": cmp.position_rel_l2,
            "ref_margin": cmp.ref_margin,
            "greedy_flip": cmp.flips,
        },
    }


class OpLike(Protocol):
    name: str
    kind: str
    layer: int | None
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]


@dataclass(frozen=True)
class OpResult:
    name: str
    kind: str
    layer: int | None
    classification: str
    input_max_abs_diff: float
    output_max_abs_diff: float


def _equal_keys(
    keys: Sequence[str], ref: Mapping[str, np.ndarray], test: Mapping[str, np.ndarray]
) -> tuple[bool, float]:
    equal, worst = True, 0.0
    for k in keys:
        if k not in ref or k not in test:
            raise KeyError(
                f"Trace key '{k}' missing from {'baseline' if k not in ref else 'candidate'}"
            )
        equal &= bitwise_equal(ref[k], test[k])
        worst = max(worst, max_abs_diff(ref[k], test[k]))
    return equal, worst


def classify_op(inputs_equal: bool, outputs_equal: bool) -> str:
    if inputs_equal:
        return "invariant" if outputs_equal else "source"
    return "absorbed" if outputs_equal else "propagated"


def attribute_ops(
    ops: Sequence[OpLike],
    ref: Mapping[str, np.ndarray],
    test: Mapping[str, np.ndarray],
) -> list[OpResult]:
    """Classify every operation of a graph from bitwise comparisons of two traces."""
    results = []
    for op in ops:
        in_eq, in_diff = _equal_keys(op.inputs, ref, test)
        out_eq, out_diff = _equal_keys(op.outputs, ref, test)
        results.append(
            OpResult(
                op.name,
                op.kind,
                op.layer,
                classify_op(in_eq, out_eq),
                in_diff,
                out_diff,
            )
        )
    return results


def summarize_attribution(results: Sequence[OpResult]) -> dict[str, Any]:
    """First source, all sources by kind, and the first layer whose residual stream differs."""
    sources = [r for r in results if r.classification == "source"]
    first_diff = next(
        (
            r
            for r in results
            if r.output_max_abs_diff != 0.0 or r.classification != "invariant"
        ),
        None,
    )
    kinds: dict[str, int] = {}
    for r in sources:
        kinds[r.kind] = kinds.get(r.kind, 0) + 1
    layers = [
        r.layer
        for r in results
        if r.classification != "invariant" and r.layer is not None
    ]
    return {
        "num_ops": len(results),
        "num_sources": len(sources),
        "first_source_op": sources[0].name if sources else None,
        "first_source_kind": sources[0].kind if sources else None,
        "first_non_invariant_op": first_diff.name if first_diff else None,
        "first_affected_layer": min(layers) if layers else None,
        "source_kinds": dict(sorted(kinds.items())),
        "sources": [r.name for r in sources],
        "counts": {c: sum(r.classification == c for r in results) for c in OP_CLASSES},
    }
