"""Multi-projection execution plans (v0.5 Runtime).

v0.2 to v0.4 replace **one** projection per run. Evaluating selective precision ("most of the
model uses a cheap configuration, a few sensitive projections use a better one") needs every
projection in a declared **scope** replaced at the same time, each with its own configuration.

An :class:`ExecutionPlan` assigns a ``base`` configuration to every :class:`ProjectionUnit` in the
scope and optional per-unit ``overrides``. Projections outside the scope, attention, norms,
embeddings and the LM head run in the baseline backend. :func:`evaluate_plan` installs one
:class:`~systolic_drift.intervention.LinearIntervention` per unit (the same hook and numerical
contract as v0.2: flatten, emulate, cast to the module dtype, add bias once, restore shape),
runs the teacher-forced forward pass and records per-unit local error and analytical cost.

Inference only. Every hook is removed when the forward pass returns or raises. Each unit must
execute exactly once per forward pass with one row per token; otherwise the plan fails loudly.

Local error at a unit is measured on **that unit's actual input**, which in a multi-unit plan
already carries upstream emulation error. ``accumulation`` compares the emulator output with
the FP64 product of the same quantised operands; ``quantization`` compares that product with
the FP64 product of the unquantised operands; ``injected`` compares the replacement with the
module's own FP32 output on the same input.
"""

import time
from collections.abc import Iterable
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn

from systolic_drift.cost import matmul_cost
from systolic_drift.emulator import EmulatorConfig
from systolic_drift.experiment import NamedConfig, TokenizedPrompt, check_agreement
from systolic_drift.intervention import InterventionMode, LinearIntervention
from systolic_drift.model_metrics import compare_logits, first_divergence_position
from systolic_drift.runtime import (
    PROJECTION_PATHS,
    ForwardOutput,
    num_decoder_layers,
    resolve_projection,
    run_forward,
)


@dataclass(frozen=True, order=True)
class ProjectionUnit:
    """One decoder projection, ordered by layer then by ``PROJECTION_PATHS`` order."""

    layer_idx: int
    projection_order: int
    projection: str

    @classmethod
    def of(cls, layer_idx: int, projection: str) -> "ProjectionUnit":
        if projection not in PROJECTION_PATHS:
            raise ValueError(
                f"Unknown projection '{projection}'; supported: {tuple(PROJECTION_PATHS)}"
            )
        if isinstance(layer_idx, bool) or not isinstance(layer_idx, int):
            raise TypeError(f"layer_idx must be an int, got {layer_idx!r}")
        return cls(layer_idx, list(PROJECTION_PATHS).index(projection), projection)

    @property
    def label(self) -> str:
        return f"L{self.layer_idx}.{self.projection}"


def decoder_units(
    model: nn.Module,
    layers: Iterable[int] | None = None,
    projections: Iterable[str] | None = None,
) -> tuple[ProjectionUnit, ...]:
    """Every (layer, projection) unit of a supported model, optionally restricted."""
    n = num_decoder_layers(model)
    layer_list = list(range(n)) if layers is None else list(layers)
    proj_list = list(PROJECTION_PATHS) if projections is None else list(projections)
    if not layer_list or not proj_list:
        raise ValueError("layers and projections must be non-empty")
    if len(set(layer_list)) != len(layer_list) or len(set(proj_list)) != len(proj_list):
        raise ValueError("Duplicate layers or projections in the scope")
    bad = [i for i in layer_list if not (0 <= i < n)]
    if bad:
        raise ValueError(
            f"Layers {bad} out of range [0, {n - 1}]: the model has {n} "
            f"decoder layers, valid values are 0 to {n - 1}"
        )
    return tuple(sorted(ProjectionUnit.of(i, p) for i in layer_list for p in proj_list))


@dataclass(frozen=True)
class ExecutionPlan:
    """``base`` for every unit in the scope, except units listed in ``overrides``."""

    plan_id: str
    base: NamedConfig
    overrides: tuple[tuple[ProjectionUnit, NamedConfig], ...] = ()
    description: str = ""

    @property
    def override_map(self) -> dict[ProjectionUnit, NamedConfig]:
        return dict(self.overrides)

    def config_for(self, unit: ProjectionUnit) -> NamedConfig:
        return self.override_map.get(unit, self.base)

    def validate(self, scope: tuple[ProjectionUnit, ...]) -> None:
        if not self.plan_id:
            raise ValueError("plan_id must be non-empty")
        if not scope:
            raise ValueError(f"Plan '{self.plan_id}': empty scope")
        for named in (self.base, *(c for _, c in self.overrides)):
            if not isinstance(named.config, EmulatorConfig):
                raise TypeError(
                    f"Plan '{self.plan_id}': config '{named.label}' is "
                    f"{type(named.config).__name__}; plans need EmulatorConfig (the analytical "
                    "cost model and the vectorised accumulators). The cycle-stepped "
                    "SystolicConfig is supported by the single-projection experiment only."
                )
            named.config.validate()
        units = [u for u, _ in self.overrides]
        if len(set(units)) != len(units):
            raise ValueError(f"Plan '{self.plan_id}': duplicate override units")
        outside = sorted(set(units) - set(scope))
        if outside:
            raise ValueError(
                f"Plan '{self.plan_id}': overrides outside the scope: "
                f"{[u.label for u in outside]}"
            )


# --------------------------------------------------------------------------------------------
# Execution
# --------------------------------------------------------------------------------------------

_COMPARISONS = ("accumulation", "quantization", "injected")
_COST_SUM_KEYS = (
    "num_macs",
    "activation_storage_bits",
    "acc_adds",
    "acc_add_bits",
    "promotion_fp32_adds",
    "random_bits",
)


class _UnitStats:
    """Streaming sums so that relative L2 over all calls equals that of the concatenation."""

    def __init__(self) -> None:
        self.sq_diff: dict[str, float] = dict.fromkeys(_COMPARISONS, 0.0)
        self.sq_ref: dict[str, float] = dict.fromkeys(_COMPARISONS, 0.0)
        self.max_abs: dict[str, float] = dict.fromkeys(_COMPARISONS, 0.0)
        self.cost: dict[str, int] = dict.fromkeys(_COST_SUM_KEYS, 0)
        self.outputs = 0
        self.weight_storage_bits = 0
        self.weight_params = 0
        self.acc_state_bits_per_output = 0

    def add(self, name: str, pred: np.ndarray, ref: np.ndarray) -> None:
        p = np.asarray(pred, dtype=np.float64)
        r = np.asarray(ref, dtype=np.float64)
        if not (np.all(np.isfinite(p)) and np.all(np.isfinite(r))):
            self.sq_diff[name] = self.max_abs[name] = float("nan")
            return
        d = p - r
        self.sq_diff[name] += float(np.sum(d * d))
        self.sq_ref[name] += float(np.sum(r * r))
        self.max_abs[name] = max(self.max_abs[name], float(np.max(np.abs(d))))

    def rel_l2(self, name: str) -> float:
        num, den = self.sq_diff[name], self.sq_ref[name]
        if np.isnan(num):
            return float("nan")
        if den == 0.0:
            return 0.0 if num == 0.0 else float("inf")
        return float(np.sqrt(num) / np.sqrt(den))


def _hooks_for(
    model: nn.Module,
    scope: tuple[ProjectionUnit, ...],
    plan: ExecutionPlan | None,
) -> list[tuple[ProjectionUnit, LinearIntervention]]:
    out = []
    for u in scope:
        target = resolve_projection(model, u.layer_idx, u.projection)
        if plan is None:
            iv = LinearIntervention(
                target.module, InterventionMode.CONTROL, module_name=target.module_name
            )
        else:
            iv = LinearIntervention(
                target.module,
                InterventionMode.INTERVENTION,
                plan.config_for(u).config,
                target.module_name,
            )
        out.append((u, iv))
    return out


def _hooked_forward(
    model: nn.Module,
    hooks: list[tuple[ProjectionUnit, LinearIntervention]],
    prompt: TokenizedPrompt,
) -> ForwardOutput:
    with ExitStack() as stack:
        for _, iv in hooks:
            stack.enter_context(iv.attached())
        out = run_forward(model, torch.tensor([prompt.input_ids], dtype=torch.long))
    rows = len(prompt.input_ids)
    for _, iv in hooks:
        if len(iv.records) != 1:
            raise RuntimeError(
                f"'{iv.module_name}' was called {len(iv.records)} times in one forward pass; "
                "plans support projections that execute exactly once per forward"
            )
        if iv.records[0].activation.shape[0] != rows:
            raise RuntimeError(
                f"'{iv.module_name}' captured {iv.records[0].activation.shape[0]} rows for a "
                f"{rows}-token prompt"
            )
    return out


def first_scope_layer(scope: tuple[ProjectionUnit, ...]) -> int:
    return min(u.layer_idx for u in scope)


def run_plan_control(
    model: nn.Module,
    prompts: list[TokenizedPrompt],
    scope: tuple[ProjectionUnit, ...],
    baseline: list[ForwardOutput],
) -> dict[str, Any]:
    """Every scope unit hooked in control mode at once; must equal the baseline bitwise."""
    hooks = _hooks_for(model, scope, None)
    outs, replay_exact = [], True
    for p in prompts:
        outs.append(_hooked_forward(model, hooks, p))
        for _, iv in hooks:
            rec = iv.records[0]
            replay_exact &= bool(
                np.array_equal(rec.replacement_output, rec.original_output)
            )
            iv.clear()
    check = check_agreement(baseline, outs, atol=0.0)
    check["replay_bitwise_exact"] = replay_exact
    check["passed"] = bool(check["passed"] and replay_exact)
    check["num_units"] = len(scope)
    del check["per_prompt"]
    return check


def evaluate_plan(
    model: nn.Module,
    prompts: list[TokenizedPrompt],
    plan: ExecutionPlan,
    scope: tuple[ProjectionUnit, ...],
    baseline: list[ForwardOutput],
    top_k: int = 5,
    keep_outputs: bool = False,
) -> dict[str, Any]:
    """Run ``plan`` over ``prompts`` and compare with ``baseline`` (same prompts, same order).

    Returns a JSON-ready dict with model-level logit metrics, per-unit local error and
    analytical cost, plan-level cost aggregates and measured wall-clock times. With
    ``keep_outputs`` the per-prompt :class:`ForwardOutput` list is returned under ``_outputs``.
    """
    if not prompts or len(prompts) != len(baseline):
        raise ValueError(
            f"{len(prompts)} prompts vs {len(baseline)} baseline outputs (need equal, > 0)"
        )
    plan.validate(scope)
    hooks = _hooks_for(model, scope, plan)
    stats = {u: _UnitStats() for u in scope}
    outs: list[ForwardOutput] = []
    emulator_wall = 0.0
    t_plan = time.perf_counter()

    for p in prompts:
        out = _hooked_forward(model, hooks, p)
        outs.append(out)
        for u, iv in hooks:
            rec = iv.records[0]
            st = stats[u]
            a64 = rec.activation.astype(np.float64)
            ref_exact = a64 @ iv.weight_t.astype(
                np.float64
            )  # bias excluded, as in both
            assert rec.simulated_matmul is not None
            assert rec.quantized_reference is not None
            st.add("accumulation", rec.simulated_matmul, rec.quantized_reference)
            st.add("quantization", rec.quantized_reference, ref_exact)
            st.add("injected", rec.replacement_output, rec.original_output)
            cfg = plan.config_for(u).config
            assert isinstance(cfg, EmulatorConfig)
            c = matmul_cost(
                cfg, rec.activation.shape[0], iv.in_features, iv.out_features
            )
            for k in _COST_SUM_KEYS:
                st.cost[k] += getattr(c, k)
            st.outputs += c.num_outputs
            st.weight_storage_bits = c.weight_storage_bits
            st.weight_params = iv.in_features * iv.out_features
            st.acc_state_bits_per_output = c.acc_state_bits_per_output
            emulator_wall += float(rec.sim_wall_time_s or 0.0)
            iv.clear()
    plan_wall = time.perf_counter() - t_plan
    del hooks

    cat = np.concatenate
    cmp = compare_logits(
        cat([b.logits for b in baseline]), cat([o.logits for o in outs]), k=top_k
    )
    first_layer = first_scope_layer(scope)
    upstream = max(
        float(np.max(np.abs(b.hidden_states[i] - o.hidden_states[i])))
        for b, o in zip(baseline, outs, strict=True)
        for i in range(first_layer + 1)
    )

    overrides = plan.override_map
    units = []
    for u in scope:
        st = stats[u]
        named = plan.config_for(u)
        units.append(
            {
                "unit": u.label,
                "layer_idx": u.layer_idx,
                "projection": u.projection,
                "config_label": named.label,
                "overridden": u in overrides,
                **{f"{n}_rel_l2": st.rel_l2(n) for n in _COMPARISONS},
                **{f"{n}_max_abs": st.max_abs[n] for n in _COMPARISONS},
                **st.cost,
                "weight_storage_bits": st.weight_storage_bits,
                "weight_params": st.weight_params,
                "acc_state_bits_per_output": st.acc_state_bits_per_output,
                "num_outputs": st.outputs,
            }
        )

    result: dict[str, Any] = {
        "plan_id": plan.plan_id,
        "base_config": plan.base.label,
        "override_configs": sorted({c.label for _, c in plan.overrides}),
        "units_in_scope": len(scope),
        "units_overridden": len(overrides),
        "overridden_units": [u.label for u in sorted(overrides)],
        "logits": cmp.summary(),
        "first_greedy_divergence_by_prompt": {
            p.prompt_id: first_divergence_position(b.logits, o.logits)
            for p, b, o in zip(prompts, baseline, outs, strict=True)
        },
        "upstream_hidden_max_abs_diff": upstream,
        "upstream_unchanged": upstream == 0.0,
        "cost": aggregate_cost(units),
        "local_error": aggregate_local_error(units),
        "measured_wall_time_s": {
            "plan_total": plan_wall,
            "emulator_total": emulator_wall,
            "forward_total": float(sum(o.wall_time_s for o in outs)),
            "baseline_forward_total": float(sum(b.wall_time_s for b in baseline)),
        },
        "units": units,
    }
    if keep_outputs:
        result["_outputs"] = outs
    return result


def aggregate_cost(units: list[dict[str, Any]]) -> dict[str, Any]:
    """Plan totals (exact integers) and normalised proxies; see :mod:`systolic_drift.cost`."""
    tot = {k: int(sum(u[k] for u in units)) for k in _COST_SUM_KEYS}
    macs = tot["num_macs"]
    outputs = int(sum(u["num_outputs"] for u in units))
    weight_bits = int(sum(u["weight_storage_bits"] for u in units))
    params = int(sum(u["weight_params"] for u in units))
    state_weighted = int(
        sum(u["acc_state_bits_per_output"] * u["num_outputs"] for u in units)
    )
    over = [u for u in units if u["overridden"]]
    over_macs = int(sum(u["num_macs"] for u in over))
    return {
        **{f"total_{k}": v for k, v in tot.items()},
        "total_weight_storage_bits": weight_bits,
        "total_weight_params": params,
        "weight_bits_per_param": weight_bits / params,
        "total_outputs": outputs,
        "acc_add_bits_per_mac": tot["acc_add_bits"] / macs,
        "acc_state_bits_per_output": state_weighted / outputs,
        "promotion_fp32_adds_per_mac": tot["promotion_fp32_adds"] / macs,
        "random_bits_per_mac": tot["random_bits"] / macs,
        "overridden_mac_fraction": over_macs / macs,
    }


def _stats(values: list[float]) -> dict[str, float | None]:
    finite = [v for v in values if np.isfinite(v)]
    if not finite:
        return {"median": None, "max": None}
    return {"median": float(np.median(finite)), "max": float(np.max(finite))}


def aggregate_local_error(units: list[dict[str, Any]]) -> dict[str, Any]:
    """Median and max over units of each local relative L2 error, overall and for overrides."""
    out: dict[str, Any] = {}
    for n in _COMPARISONS:
        key = f"{n}_rel_l2"
        out[n] = _stats([u[key] for u in units])
        out[f"{n}_overridden"] = _stats([u[key] for u in units if u["overridden"]])
        out[f"{n}_base"] = _stats([u[key] for u in units if not u["overridden"]])
    return out
