"""Analytical tests for the v0.3 invariance analysis (NumPy only) and a Core batch-invariance
property of the simulator."""

import numpy as np
import pytest

from systolic_drift import SystolicArraySimulator, SystolicConfig
from systolic_drift.invariance import (
    OpResult,
    array_digest,
    attribute_ops,
    bitwise_equal,
    classify_op,
    compare_request,
    max_abs_diff,
    run_to_run_check,
    summarize_attribution,
)
from systolic_drift.tracing import Op


class TestPrimitives:
    def test_digest_detects_single_ulp_and_shape(self) -> None:
        a = np.arange(12, dtype=np.float32).reshape(3, 4)
        b = a.copy()
        assert array_digest(a) == array_digest(b)
        b[1, 2] = np.nextafter(b[1, 2], np.float32(np.inf))
        assert array_digest(a) != array_digest(b)
        assert array_digest(a) != array_digest(a.reshape(4, 3))
        assert array_digest(a) != array_digest(a.astype(np.float64))

    def test_bitwise_equal_semantics(self) -> None:
        a = np.array([0.0, 1.0], dtype=np.float32)
        assert bitwise_equal(a, a.copy())
        assert not bitwise_equal(a, np.array([-0.0, 1.0], dtype=np.float32))
        assert not bitwise_equal(a, a.astype(np.float64))
        assert not bitwise_equal(a, a[:1])

    def test_max_abs_diff_nan_and_shape(self) -> None:
        a = np.array([1.0, np.nan, 3.0])
        assert max_abs_diff(a, a.copy()) == 0.0
        assert max_abs_diff(a, np.array([1.0, 2.0, 3.0])) == float("inf")
        assert max_abs_diff(a, np.array([1.5, np.nan, 2.0])) == 1.0
        assert max_abs_diff(a, a[:2]) == float("inf")
        assert max_abs_diff(np.zeros(0), np.zeros(0)) == 0.0

    def test_run_to_run_check(self) -> None:
        x = np.ones((2, 3), dtype=np.float32)
        ok = run_to_run_check([x, x.copy(), x.copy()])
        assert ok == {"num_runs": 3, "bitwise_deterministic": True, "max_abs_diff": 0.0}
        y = x.copy()
        y[0, 0] += 0.25
        bad = run_to_run_check([x, x.copy(), y])
        assert not bad["bitwise_deterministic"] and bad["max_abs_diff"] == 0.25
        with pytest.raises(ValueError, match=">= 2 runs"):
            run_to_run_check([x])


class TestCompareRequest:
    def test_identical_logits(self) -> None:
        z = np.random.default_rng(0).normal(size=(5, 11)).astype(np.float32)
        r = compare_request(z, z.copy(), top_k=3)
        assert r["bitwise_equal"] and r["positions_differing"] == 0
        assert r["first_differing_position"] is None
        assert r["first_greedy_divergence_position"] is None
        assert r["kl_max"] == 0.0 and r["greedy_flip_count"] == 0
        assert r["logit_max_abs_error"] == 0.0

    def test_constructed_difference(self) -> None:
        ref = np.array(
            [[3.0, 1.0, 0.0], [2.0, 1.9, 0.0], [0.0, 0.0, 5.0]], dtype=np.float32
        )
        test = ref.copy()
        test[1] = [1.9, 2.0, 0.0]  # flips argmax at position 1 (margin 0.1)
        r = compare_request(ref, test, top_k=2)
        assert not r["bitwise_equal"]
        assert r["positions_differing"] == 1 and r["first_differing_position"] == 1
        assert r["first_greedy_divergence_position"] == 1
        assert r["greedy_flip_count"] == 1
        assert r["ref_margin_at_flips_max"] == pytest.approx(0.1, abs=1e-6)
        assert r["logit_max_abs_error"] == pytest.approx(0.1, abs=1e-6)
        assert r["per_position"]["kl"][0] == 0.0 and r["per_position"]["kl"][1] > 0

    def test_shape_mismatch(self) -> None:
        with pytest.raises(ValueError, match="shape mismatch"):
            compare_request(np.zeros((2, 3)), np.zeros((3, 3)))


class TestAttribution:
    def test_classification_truth_table(self) -> None:
        assert classify_op(True, True) == "invariant"
        assert classify_op(True, False) == "source"
        assert classify_op(False, False) == "propagated"
        assert classify_op(False, True) == "absorbed"

    def _chain(self) -> list[Op]:
        return [
            Op("a", "a", 0, ("x",), ("y",)),
            Op("b", "b", 0, ("y",), ("z",)),
            Op("c", "c", 1, ("z", "x"), ("w",)),
        ]

    def test_source_then_propagation(self) -> None:
        base = {k: np.array([1.0, 2.0]) for k in "xyzw"}
        test = dict(base)
        test["z"] = np.array([1.0, 2.5])  # b changes its output with identical input
        test["w"] = np.array([0.0, 0.0])
        res = attribute_ops(self._chain(), base, test)
        assert [r.classification for r in res] == ["invariant", "source", "propagated"]
        assert res[1].output_max_abs_diff == 0.5
        s = summarize_attribution(res)
        assert s["first_source_op"] == "b" and s["source_kinds"] == {"b": 1}
        assert s["first_affected_layer"] == 0
        assert s["counts"] == {
            "invariant": 1,
            "source": 1,
            "propagated": 1,
            "absorbed": 0,
        }

    def test_absorbed_difference(self) -> None:
        base = {k: np.array([1.0]) for k in "xyzw"}
        test = dict(base, y=np.array([1.5]))  # a is a source, b absorbs it
        res = attribute_ops(self._chain(), base, test)
        assert [r.classification for r in res] == ["source", "absorbed", "invariant"]

    def test_missing_key_raises(self) -> None:
        base = {k: np.array([1.0]) for k in "xyz"}
        with pytest.raises(KeyError, match="'w'"):
            attribute_ops(self._chain(), base, dict(base))

    def test_summary_without_differences(self) -> None:
        res = [OpResult("a", "a", None, "invariant", 0.0, 0.0)]
        s = summarize_attribution(res)
        assert s["first_source_op"] is None and s["first_affected_layer"] is None
        assert s["first_non_invariant_op"] is None


@pytest.mark.parametrize(
    "dataflow,loop_order",
    [
        ("weight_stationary", "M-N-K"),
        ("weight_stationary", "K-N-M"),
        ("output_stationary", "M-N-K"),
        ("output_stationary", "K-M-N"),
    ],
)
def test_simulator_is_row_wise_batch_invariant(dataflow: str, loop_order: str) -> None:
    """Core property: each output row's reduction schedule is independent of M, so a request's
    rows are bitwise identical whether it is multiplied alone or stacked with other rows. The
    emulated kernels therefore model no shape-dependent kernel selection (documented limit)."""
    rng = np.random.default_rng(1)
    a = rng.normal(size=(11, 37)).astype(np.float32)
    w = rng.normal(size=(37, 9)).astype(np.float32)
    cfg = SystolicConfig(
        4, 4, dataflow, loop_order, input_dtype="bf16", acc_dtype="bf16"
    )  # type: ignore[arg-type]
    sim = SystolicArraySimulator(cfg)
    full = sim.matmul(a, w).output
    alone = sim.matmul(a[3:6], w).output
    assert bitwise_equal(full[3:6], alone)
