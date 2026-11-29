"""Pareto frontier and error-budget selection (v0.5 Analysis)."""

import math

import pytest

from systolic_drift.pareto import (
    DEFAULT_BUDGETS,
    ErrorBudget,
    cheapest_within_budget,
    pareto_front,
    parse_budget,
)


class TestParetoFront:
    def test_known_frontier(self) -> None:
        pts = [(1, 10), (2, 5), (3, 5), (4, 1), (2, 8), (5, 0.5)]
        assert pareto_front(pts) == [True, True, False, True, False, True]

    def test_duplicates_both_on_frontier(self) -> None:
        assert pareto_front([(1, 1), (1, 1), (2, 2)]) == [True, True, False]

    def test_equal_cost_lower_error_dominates(self) -> None:
        assert pareto_front([(1, 2), (1, 1)]) == [False, True]

    def test_non_finite_excluded_and_never_dominates(self) -> None:
        assert pareto_front([(0, math.nan), (1, 1), (math.inf, 0)]) == [
            False,
            True,
            False,
        ]

    def test_empty_and_single(self) -> None:
        assert pareto_front([]) == []
        assert pareto_front([(3, 3)]) == [True]


def _plan(pid: str, cost: float, kl: float, flips: float) -> dict[str, object]:
    return {"plan_id": pid, "cost": cost, "kl_mean": kl, "greedy_flip_rate": flips}


class TestBudget:
    def test_satisfied_is_inclusive(self) -> None:
        b = ErrorBudget("b", 1e-3, 0.0)
        assert b.satisfied_by({"kl_mean": 1e-3, "greedy_flip_rate": 0.0})
        assert not b.satisfied_by({"kl_mean": 1.1e-3, "greedy_flip_rate": 0.0})
        assert not b.satisfied_by({"kl_mean": 0.0, "greedy_flip_rate": 0.0125})
        assert not b.satisfied_by({"kl_mean": math.nan, "greedy_flip_rate": 0.0})

    def test_cheapest_and_ties(self) -> None:
        plans = [
            _plan("expensive", 24, 1e-6, 0),
            _plan("cheap_bad", 8, 5e-2, 0.1),
            _plan("mid_b", 10, 5e-4, 0),
            _plan("mid_a", 10, 5e-4, 0),
            _plan("mid_worse", 10, 9e-4, 0),
        ]
        b = ErrorBudget("moderate", 1e-3, 0.025)
        assert cheapest_within_budget(plans, b, "cost")["plan_id"] == "mid_a"  # type: ignore[index]
        strict = ErrorBudget("strict", 1e-7, 0.0)
        assert cheapest_within_budget(plans, strict, "cost") is None
        loose = ErrorBudget("loose", 1.0, 1.0)
        assert cheapest_within_budget(plans, loose, "cost")["plan_id"] == "cheap_bad"  # type: ignore[index]

    def test_validation_and_parsing(self) -> None:
        for b in DEFAULT_BUDGETS:
            b.validate()
        with pytest.raises(ValueError, match="max_kl_mean"):
            ErrorBudget("x", -1, 0).validate()
        with pytest.raises(ValueError, match="max_flip_rate"):
            ErrorBudget("x", 1, 2).validate()
        with pytest.raises(ValueError, match="label"):
            ErrorBudget("", 1, 0).validate()
        assert parse_budget("tight:1e-5:0") == ErrorBudget("tight", 1e-5, 0.0)
        with pytest.raises(ValueError, match="LABEL"):
            parse_budget("tight:1e-5")
        with pytest.raises(ValueError, match="invalid budget"):
            parse_budget("tight:abc:0")
