"""Analytical tests for final-logit and projection error-budget metrics."""

import math

import numpy as np
import pytest

from systolic_drift.dtypes import quantize_tensor
from systolic_drift.model_metrics import (
    compare_logits,
    first_divergence_position,
    greedy_flips,
    kl_divergence,
    log_softmax,
    projection_error_budget,
    propagation_ratio,
    top1_top2_margin,
    top_k_indices,
    top_k_overlap,
)


class TestLogSoftmaxAndKL:
    def test_log_softmax_matches_closed_form_and_is_shift_stable(self) -> None:
        z = np.array([[0.0, math.log(3.0)]])
        np.testing.assert_allclose(
            np.exp(log_softmax(z)), [[0.25, 0.75]], rtol=0, atol=1e-15
        )
        # Large shifts must not overflow.
        np.testing.assert_allclose(log_softmax(z + 1e4), log_softmax(z), atol=1e-12)

    def test_kl_is_zero_for_identical_logits(self) -> None:
        rng = np.random.default_rng(0)
        z = rng.normal(size=(7, 50)) * 5.0
        kl = kl_divergence(z, z.copy())
        assert kl.shape == (7,)
        assert np.all(kl == 0.0)

    def test_kl_is_invariant_to_per_row_logit_shift(self) -> None:
        z = np.array([[1.0, 2.0, 3.0]])
        assert kl_divergence(z, z + 17.0)[0] == pytest.approx(0.0, abs=1e-15)

    def test_kl_matches_analytical_two_token_example(self) -> None:
        # P_ref = (0.5, 0.5), P_test = (0.25, 0.75)
        ref = np.array([[0.0, 0.0]])
        test = np.array([[0.0, math.log(3.0)]])
        expected = 0.5 * math.log(0.5 / 0.25) + 0.5 * math.log(0.5 / 0.75)
        assert kl_divergence(ref, test)[0] == pytest.approx(expected, rel=1e-13)

    def test_kl_direction_is_ref_to_test(self) -> None:
        ref = np.array([[0.0, 0.0]])
        test = np.array([[0.0, math.log(3.0)]])
        assert kl_divergence(ref, test)[0] != pytest.approx(kl_divergence(test, ref)[0])

    def test_kl_handles_probabilities_that_underflow(self) -> None:
        ref = np.array([[0.0, -2000.0]])  # P_ref[1] underflows to exactly 0
        test = np.array([[0.0, 0.0]])
        assert kl_divergence(ref, test)[0] == pytest.approx(math.log(2.0), rel=1e-12)

    def test_kl_propagates_non_finite_as_nan(self) -> None:
        ref = np.array([[0.0, 1.0]])
        test = np.array([[0.0, np.nan]])
        assert np.isnan(kl_divergence(ref, test)[0])


class TestTokenMetrics:
    def test_flip_rate_zero_for_identical_logits(self) -> None:
        z = np.random.default_rng(1).normal(size=(5, 9))
        assert not greedy_flips(z, z).any()
        assert compare_logits(z, z).summary()["greedy_flip_rate"] == 0.0

    def test_flip_rate_constructed_example(self) -> None:
        ref = np.array(
            [[3.0, 1.0, 0.0], [0.0, 2.0, 1.0], [1.0, 0.0, 5.0], [2.0, 2.1, 0.0]]
        )
        test = np.array(
            [[3.0, 1.0, 0.0], [0.0, 1.0, 2.0], [1.0, 0.0, 5.0], [2.2, 2.1, 0.0]]
        )
        np.testing.assert_array_equal(
            greedy_flips(ref, test), [False, True, False, True]
        )
        assert compare_logits(ref, test, k=2).summary()["greedy_flip_rate"] == 0.5

    def test_argmax_tie_resolves_to_lowest_id(self) -> None:
        ref = np.array([[1.0, 1.0, 0.0]])
        test = np.array([[1.0, 1.0 + 1e-9, 0.0]])
        assert greedy_flips(ref, test)[0]

    def test_top_k_indices_and_overlap(self) -> None:
        ref = np.array([[5.0, 4.0, 3.0, 2.0, 1.0]])
        test = np.array([[5.0, 1.0, 3.0, 4.5, 2.0]])
        np.testing.assert_array_equal(top_k_indices(ref, 3), [[0, 1, 2]])
        np.testing.assert_array_equal(top_k_indices(test, 3), [[0, 3, 2]])
        assert top_k_overlap(ref, test, 3)[0] == pytest.approx(2.0 / 3.0)
        assert top_k_overlap(ref, test, 1)[0] == 1.0
        assert top_k_overlap(ref, test, 5)[0] == 1.0

    def test_top_k_rejects_invalid_k(self) -> None:
        z = np.zeros((1, 4))
        with pytest.raises(ValueError, match="k must be"):
            top_k_indices(z, 0)
        with pytest.raises(ValueError, match="k must be"):
            top_k_indices(z, 5)

    def test_margin_known_values(self) -> None:
        z = np.array([[1.0, 4.0, 2.5], [3.0, 3.0, -1.0]])
        np.testing.assert_allclose(top1_top2_margin(z), [1.5, 0.0])
        with pytest.raises(ValueError, match="vocab >= 2"):
            top1_top2_margin(np.zeros((2, 1)))

    def test_first_divergence_position(self) -> None:
        ref = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
        test = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        assert first_divergence_position(ref, test) == 2
        assert first_divergence_position(ref, ref) is None

    def test_compare_logits_summary_fields(self) -> None:
        ref = np.array([[2.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        test = np.array([[2.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        cmp = compare_logits(ref, test, k=1)
        s = cmp.summary()
        assert s["num_positions"] == 2
        assert s["greedy_flip_count"] == 1
        assert s["top1_overlap_mean"] == 0.5
        assert s["ref_margin_min"] == 1.0
        assert s["ref_margin_at_flips_max"] == 1.0
        assert s["logit_rel_l2"] == pytest.approx(math.sqrt(2.0) / math.sqrt(5.0))
        assert s["non_finite_count"] == 0

    def test_shape_validation(self) -> None:
        with pytest.raises(ValueError, match="shape mismatch"):
            kl_divergence(np.zeros((2, 3)), np.zeros((3, 3)))
        with pytest.raises(ValueError, match="positions, vocab"):
            kl_divergence(np.zeros(3), np.zeros(3))
        with pytest.raises(ValueError, match="non-empty"):
            compare_logits(np.zeros((0, 3)), np.zeros((0, 3)))


class TestPropagationRatio:
    def test_ratio_and_zero_denominator(self) -> None:
        assert propagation_ratio(0.02, 0.01) == pytest.approx(2.0)
        assert propagation_ratio(0.0, 0.0) is None
        assert propagation_ratio(0.1, 0.0) is None
        assert propagation_ratio(float("nan"), 0.1) is None


class TestProjectionErrorBudget:
    def test_budget_components_on_small_example(self) -> None:
        a = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        w_t = np.array([[0.5, -1.0], [0.25, 2.0]], dtype=np.float32)
        bias = np.array([1.0, -1.0], dtype=np.float32)
        exact = a.astype(np.float64) @ w_t.astype(np.float64)
        original = exact + bias
        sim = exact + np.array([[1e-3, 0.0], [0.0, 0.0]])
        replacement = sim + bias
        budget = projection_error_budget(
            a, w_t, bias, sim, original, replacement, "fp32"
        )
        # These operands are exactly representable in fp32, so quantisation error is zero.
        assert budget["input_quantization_error"]["rel_l2"] == 0.0
        assert budget["backend_vs_exact"]["rel_l2"] == 0.0
        assert budget["accumulation_error"]["max_abs"] == pytest.approx(1e-3)
        assert budget["injected_perturbation"]["max_abs"] == pytest.approx(1e-3)
        assert budget["simulated_vs_exact"]["rel_l2"] == pytest.approx(
            1e-3 / np.linalg.norm(exact)
        )

    def test_input_quantization_component_matches_direct_computation(self) -> None:
        rng = np.random.default_rng(3)
        a = rng.normal(size=(4, 8)).astype(np.float32)
        w_t = rng.normal(size=(8, 3)).astype(np.float32)
        exact = a.astype(np.float64) @ w_t.astype(np.float64)
        q = quantize_tensor(a, "bf16").astype(np.float64) @ quantize_tensor(
            w_t, "bf16"
        ).astype(np.float64)
        budget = projection_error_budget(a, w_t, None, q, exact, q, "bf16")
        expected = np.linalg.norm(q - exact) / np.linalg.norm(exact)
        assert budget["input_quantization_error"]["rel_l2"] == pytest.approx(expected)
        assert budget["accumulation_error"]["rel_l2"] == 0.0

    def test_budget_rejects_bad_shapes(self) -> None:
        a = np.ones((2, 3))
        w_t = np.ones((3, 4))
        good = np.ones((2, 4))
        with pytest.raises(ValueError, match="Incompatible"):
            projection_error_budget(a, np.ones((2, 4)), None, good, good, good, "fp32")
        with pytest.raises(ValueError, match="simulated_matmul"):
            projection_error_budget(a, w_t, None, np.ones((4, 2)), good, good, "fp32")
        with pytest.raises(ValueError, match="bias"):
            projection_error_budget(a, w_t, np.ones(3), good, good, good, "fp32")


class TestSelectionMatchesFullSort:
    """v1.0: partition-based top-k and margin equal the full-sort definitions exactly."""

    @staticmethod
    def _ref_topk(z: np.ndarray, k: int) -> np.ndarray:
        return np.argsort(-z, axis=1, kind="stable")[:, :k]

    @pytest.mark.parametrize("k", [1, 2, 5, 17])
    def test_random_with_heavy_ties(self, k):
        rng = np.random.default_rng(k)
        # Integer-valued logits over a 2000-token vocabulary: many exact ties at the boundary.
        z = rng.integers(-20, 20, size=(40, 2000)).astype(np.float32)
        z[0, :] = 1.0  # a row that is one big tie
        z[1, ::7] = -0.0  # signed zeros compare equal to +0.0
        np.testing.assert_array_equal(top_k_indices(z, k), self._ref_topk(z, k))

    def test_infinities_and_float64(self):
        rng = np.random.default_rng(0)
        z = rng.standard_normal((6, 500))
        z[0, 10] = np.inf
        z[1, :3] = -np.inf
        z[2, [4, 9]] = np.inf
        np.testing.assert_array_equal(top_k_indices(z, 5), self._ref_topk(z, 5))

    def test_nan_rows_use_full_sort_semantics(self):
        z = np.arange(300, dtype=np.float32).reshape(2, 150)
        z[0, 149] = np.nan
        np.testing.assert_array_equal(top_k_indices(z, 3), self._ref_topk(z, 3))

    def test_margin_matches_sort(self):
        rng = np.random.default_rng(1)
        z = rng.integers(-5, 5, size=(30, 1000)).astype(np.float32)
        z[0, 3] = np.inf
        z[1, 7] = np.nan
        ref = np.sort(z, axis=1)[:, -2:]
        np.testing.assert_array_equal(top1_top2_margin(z), ref[:, 1] - ref[:, 0])
