"""Pareto frontiers and error-budget selection over evaluated execution plans (v0.5 Analysis).

Pure Python, independent of model loading. Both objectives are minimised (cost, error).

* A point ``p`` **dominates** ``q`` when ``p.cost <= q.cost`` and ``p.error <= q.error`` with at
  least one strict inequality. Points that are equal in both objectives do not dominate each
  other, so duplicates are all on the frontier. Points with a non-finite coordinate are never on
  the frontier and never dominate anything.
* An :class:`ErrorBudget` bounds the mean KL divergence and the greedy flip rate of a plan
  against the declared behavioural reference. :func:`cheapest_within_budget` returns the
  lowest-cost **evaluated** plan that satisfies it. This is the cheapest plan among those that
  were actually measured, not a global optimum over all possible plans.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


def _finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def pareto_front(points: Sequence[tuple[float, float]]) -> list[bool]:
    """Return a mask of non-dominated ``(cost, error)`` points (both minimised)."""
    valid = [_finite(c) and _finite(e) for c, e in points]
    mask = []
    for i, (c, e) in enumerate(points):
        if not valid[i]:
            mask.append(False)
            continue
        dominated = any(
            valid[j]
            and points[j][0] <= c
            and points[j][1] <= e
            and (points[j][0] < c or points[j][1] < e)
            for j in range(len(points))
            if j != i
        )
        mask.append(not dominated)
    return mask


@dataclass(frozen=True)
class ErrorBudget:
    """Model-level error budget: ``kl_mean <= max_kl_mean`` and ``flip_rate <= max_flip_rate``."""

    label: str
    max_kl_mean: float
    max_flip_rate: float

    def validate(self) -> None:
        if not self.label:
            raise ValueError("budget label must be non-empty")
        for name in ("max_kl_mean", "max_flip_rate"):
            v = getattr(self, name)
            if not _finite(v) or v < 0:
                raise ValueError(f"{name} must be a finite number >= 0, got {v!r}")
        if self.max_flip_rate > 1:
            raise ValueError(f"max_flip_rate must be <= 1, got {self.max_flip_rate}")

    def satisfied_by(self, metrics: Mapping[str, Any]) -> bool:
        """``metrics`` needs ``kl_mean`` and ``greedy_flip_rate``; non-finite values fail."""
        kl, flips = metrics["kl_mean"], metrics["greedy_flip_rate"]
        if not (_finite(kl) and _finite(flips)):
            return False
        return kl <= self.max_kl_mean and flips <= self.max_flip_rate


# Declared before the v0.5 canonical run (docs/methods/selective-precision.md, error budgets);
# not tuned afterwards.
DEFAULT_BUDGETS: tuple[ErrorBudget, ...] = (
    ErrorBudget("loose", max_kl_mean=1e-2, max_flip_rate=0.05),
    ErrorBudget("moderate", max_kl_mean=1e-3, max_flip_rate=0.025),
    ErrorBudget("strict", max_kl_mean=1e-4, max_flip_rate=0.0),
)


def parse_budget(text: str) -> ErrorBudget:
    """Parse ``LABEL:MAX_KL_MEAN:MAX_FLIP_RATE``, e.g. ``tight:1e-5:0``."""
    parts = text.split(":")
    if len(parts) != 3:
        raise ValueError(f"expected LABEL:MAX_KL_MEAN:MAX_FLIP_RATE, got '{text}'")
    try:
        budget = ErrorBudget(parts[0], float(parts[1]), float(parts[2]))
    except ValueError as exc:
        raise ValueError(f"invalid budget '{text}': {exc}") from exc
    budget.validate()
    return budget


def cheapest_within_budget(
    plans: Sequence[Mapping[str, Any]],
    budget: ErrorBudget,
    cost_key: str,
) -> Mapping[str, Any] | None:
    """Lowest-``cost_key`` plan satisfying ``budget``; ties by lower ``kl_mean``, then ``plan_id``.

    Each plan mapping needs ``plan_id``, ``cost_key``, ``kl_mean`` and ``greedy_flip_rate``.
    Returns ``None`` when no evaluated plan satisfies the budget.
    """
    budget.validate()
    feasible = [p for p in plans if _finite(p[cost_key]) and budget.satisfied_by(p)]
    if not feasible:
        return None
    return min(feasible, key=lambda p: (p[cost_key], p["kl_mean"], p["plan_id"]))
