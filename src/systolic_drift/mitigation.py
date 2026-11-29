"""Numerical mitigation and cost/accuracy optimisation experiment (v0.5).

Question: given a model-level error budget, which evaluated execution configuration satisfies it
at the lowest analytical arithmetic cost, and when is selective precision (upgrading only the most
sensitive projections) or a different reduction schedule worth it?

Procedure, for each :class:`StrategyFamily` (one operand format, so that only the accumulator or
only the weight format changes within a family):

1. **Validity.** The unmodified model is run twice on the calibration and the held-out prompts
   (run-to-run determinism, tolerance 0). Every projection in the scope is then hooked at once
   in control mode (original outputs replayed); logits and hidden states must equal the baseline
   bitwise. If either fails, no plan is run.
2. **Uniform plans.** Every projection in the scope uses the same configuration.
3. **Sensitivity profiling.** For each selective sweep's cheap ``base`` configuration, one
   projection at a time is replaced (the v0.2 single-projection experiment) and its mean KL on the
   calibration prompts is recorded. Units are ranked by it, most sensitive first (ties by layer,
   then projection order). This ranking is a heuristic: single-unit sensitivity in an otherwise
   native model need not equal a unit's contribution when every projection is perturbed.
4. **Selective plans.** Every scope unit uses ``base`` except the top-``k`` ranked units, which use
   ``upgrade``. **Reverse controls** upgrade the ``k`` *least* sensitive units at the same ``k``,
   so that the value of the ranking itself is measured rather than assumed.
5. **Pareto and budgets.** On the calibration prompts, each family's frontier is computed over
   (analytical cost, mean KL). For each :class:`~systolic_drift.pareto.ErrorBudget` the cheapest
   evaluated plan that satisfies it is selected.
6. **Held-out validation.** Frontier plans and budget selections are re-evaluated on held-out
   prompts that share no prompt id or text hash with the calibration set, against a held-out
   baseline. Whether the selection still satisfies its budget is reported, not assumed.

The behavioural reference is the unmodified model on the same backend (not mathematically exact).
Costs are analytical counts (:mod:`systolic_drift.cost`), never simulated cycles or measured time.
Wall-clock times are measured on this machine for the NumPy emulator and the model forward pass;
no strategy here executes natively on the M1, so they are not hardware overheads.
"""

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any

import torch
from torch import nn

from systolic_drift.config_sets import CONFIG_SETS
from systolic_drift.emulator import (
    EmulatorConfig,
    FP64AccumulatorConfig,
    config_summary,
)
from systolic_drift.experiment import (
    NamedConfig,
    TokenizedPrompt,
    check_agreement,
    compare_forward_outputs,
    environment_metadata,
    git_state,
    model_metadata,
    package_version,
    prompt_records,
)
from systolic_drift.pareto import (
    DEFAULT_BUDGETS,
    ErrorBudget,
    cheapest_within_budget,
    pareto_front,
)
from systolic_drift.plans import (
    ExecutionPlan,
    ProjectionUnit,
    evaluate_plan,
    run_plan_control,
)
from systolic_drift.runtime import ForwardOutput, run_forward

SCHEMA_VERSION = "0.5"

# Every selection row carries every field (None when nothing is selected or no held-out run
# exists), so selections.csv has the same columns for any subset of families.
SELECTION_FIELDS = (
    "family",
    "budget",
    "max_kl_mean",
    "max_flip_rate",
    "cost_axis",
    "plan_id",
    "cost",
    "kl_mean",
    "greedy_flip_rate",
    "holdout_kl_mean",
    "holdout_greedy_flip_rate",
    "holdout_satisfied",
)

COST_AXES = (
    "acc_add_bits_per_mac",
    "acc_state_bits_per_output",
    "weight_bits_per_param",
    "promotion_fp32_adds_per_mac",
)

# --------------------------------------------------------------------------------------------
# Strategy families
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SelectiveSweep:
    """Upgrade the top-``k`` most sensitive units from ``base`` to ``upgrade``."""

    base: NamedConfig
    upgrade: NamedConfig
    ks: tuple[int, ...]
    reverse_ks: tuple[int, ...] = ()

    @property
    def label(self) -> str:
        return f"{self.base.label}+{self.upgrade.label}"


@dataclass(frozen=True)
class StrategyFamily:
    """Configurations sharing one operand format. ``cost_axes[0]`` is the primary cost axis."""

    name: str
    description: str
    uniform: tuple[NamedConfig, ...]
    sweeps: tuple[SelectiveSweep, ...] = ()
    cost_axes: tuple[str, ...] = ("acc_add_bits_per_mac",)

    def validate(self) -> None:
        if not self.name or "." in self.name:
            raise ValueError(
                f"family name must be non-empty without '.', got '{self.name}'"
            )
        if not self.uniform:
            raise ValueError(f"family '{self.name}' needs at least one uniform config")
        labels = [c.label for c in self.uniform]
        if len(set(labels)) != len(labels):
            raise ValueError(f"family '{self.name}': duplicate uniform labels")
        if not self.cost_axes or any(a not in COST_AXES for a in self.cost_axes):
            raise ValueError(
                f"family '{self.name}': cost axes {self.cost_axes} must be in {COST_AXES}"
            )
        configs = [
            *self.uniform,
            *(c for s in self.sweeps for c in (s.base, s.upgrade)),
        ]
        for c in configs:
            if not isinstance(c.config, EmulatorConfig):
                raise TypeError(
                    f"family '{self.name}': '{c.label}' must be an EmulatorConfig"
                )
            c.config.validate()
        acts = {c.config.activation_format for c in configs}  # type: ignore[union-attr]
        weights = {c.config.resolved_weight_format for c in configs}  # type: ignore[union-attr]
        accs = {type(c.config.accumulator) for c in configs}  # type: ignore[union-attr]
        if self.cost_axes[0] == "weight_bits_per_param":
            if len(acts) != 1 or len(accs) != 1:
                raise ValueError(
                    f"family '{self.name}': weight-format families must share the activation "
                    "format and the accumulator"
                )
        elif len(acts) != 1 or len(weights) != 1:
            raise ValueError(
                f"family '{self.name}': accumulator families must share one operand format "
                f"(got activations {sorted(acts)}, weights {sorted(weights)})"
            )
        for s in self.sweeps:
            for k in (*s.ks, *s.reverse_ks):
                if isinstance(k, bool) or not isinstance(k, int) or k < 1:
                    raise ValueError(
                        f"sweep '{s.label}': k must be a positive int, got {k!r}"
                    )


def _cs(label: str) -> NamedConfig:
    for configs in CONFIG_SETS.values():
        for c in configs:
            if c.label == label:
                return c
    raise KeyError(label)


FLOOR_CONFIG = NamedConfig(
    "fp32_fp64acc",
    EmulatorConfig("fp32", FP64AccumulatorConfig()),
    "FP32 operands (a no-op for an FP32 model) and FP64 accumulation in every scope projection: "
    "the emulation noise floor. It replaces the backend's FP32 BLAS results with more accurate "
    "ones, so its model-level deviation is the floor below which no plan can be distinguished "
    "from the baseline.",
)

V05_FAMILIES: tuple[StrategyFamily, ...] = (
    StrategyFamily(
        "bf16-accumulation",
        "BF16 operands in every projection; only the accumulator changes: BF16 sequential "
        "(cheapest), BF16 in 16-element K chunks, BF16 with Kahan compensation, FP32, and FP64 "
        "(the BF16-operand accuracy floor). Selective sweeps upgrade the most sensitive "
        "projections to FP32 accumulation, from a sequential or a chunked BF16 base.",
        uniform=tuple(
            _cs(x)
            for x in (
                "bf16_bf16acc_seq_rne",
                "bf16_bf16acc_chunk16_rne",
                "bf16_bf16acc_seq_kahan",
                "bf16_fp32acc_seq_rne",
                "bf16_fp64acc",
            )
        ),
        sweeps=(
            SelectiveSweep(
                _cs("bf16_bf16acc_seq_rne"),
                _cs("bf16_fp32acc_seq_rne"),
                ks=(1, 2, 4, 8, 16, 32, 64, 128),
                reverse_ks=(4, 16, 64),
            ),
            SelectiveSweep(
                _cs("bf16_bf16acc_chunk16_rne"),
                _cs("bf16_fp32acc_seq_rne"),
                ks=(2, 8, 32),
            ),
        ),
        cost_axes=("acc_add_bits_per_mac", "acc_state_bits_per_output"),
    ),
    StrategyFamily(
        "fp8-promotion",
        "Per-tensor-scaled FP8 E4M3 operands in every projection; Hopper-inspired 14-bit "
        "accumulation (paper-derived emulator, not hardware) with FP32 promotion every N_C "
        "products, versus FP64 accumulation (the FP8-operand accuracy floor). The selective "
        "sweep adds promotion every 128 products to the most sensitive projections.",
        uniform=tuple(
            _cs(x)
            for x in (
                "fp8t_hopper_ncinf",
                "fp8t_hopper_nc128",
                "fp8t_hopper_nc32",
                "fp8t_fp64acc",
            )
        ),
        sweeps=(
            SelectiveSweep(
                _cs("fp8t_hopper_ncinf"), _cs("fp8t_hopper_nc128"), ks=(4, 16, 64)
            ),
        ),
        cost_axes=("acc_add_bits_per_mac", "promotion_fp32_adds_per_mac"),
    ),
    StrategyFamily(
        "weight-format",
        "BF16 activations and FP64 accumulation in every projection; only the weight format "
        "changes (MXFP4, NVFP4, MXFP8 E4M3, BF16). The selective sweep keeps the most sensitive "
        "projections' weights in MXFP8 and the rest in MXFP4 (mixed-precision weight "
        "quantisation). Cost axis: weight storage bits per parameter, including scales.",
        uniform=CONFIG_SETS["v0.5-weight-formats"],
        sweeps=(
            SelectiveSweep(
                _cs("a16_wmxfp4_fp64acc"),
                _cs("a16_wmxfp8_fp64acc"),
                ks=(1, 2, 4, 8, 16, 32, 64),
                reverse_ks=(4, 16, 64),
            ),
        ),
        cost_axes=("weight_bits_per_param",),
    ),
)
FAMILIES_BY_NAME = {f.name: f for f in V05_FAMILIES}


@dataclass(frozen=True)
class MitigationSpec:
    families: tuple[StrategyFamily, ...] = V05_FAMILIES
    budgets: tuple[ErrorBudget, ...] = DEFAULT_BUDGETS
    top_k: int = 5
    include_floor: bool = True
    max_plans: int = 96
    notes: dict[str, Any] = field(default_factory=dict)

    def effective_ks(self, sweep: SelectiveSweep, num_units: int) -> tuple[int, ...]:
        """k values strictly below the scope size (k = all units is the uniform upgrade)."""
        return tuple(k for k in sweep.ks if k < num_units)

    def effective_reverse_ks(
        self, sweep: SelectiveSweep, num_units: int
    ) -> tuple[int, ...]:
        return tuple(k for k in sweep.reverse_ks if k < num_units)

    def num_plans(self, num_units: int) -> int:
        n = int(self.include_floor)
        for f in self.families:
            n += len(f.uniform)
            for s in f.sweeps:
                n += len(self.effective_ks(s, num_units))
                n += len(self.effective_reverse_ks(s, num_units))
        return n

    def validate(self, num_units: int | None = None) -> None:
        if not self.families:
            raise ValueError("at least one strategy family is required")
        names = [f.name for f in self.families]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate family names {names}")
        for f in self.families:
            f.validate()
        if not self.budgets:
            raise ValueError("at least one error budget is required")
        for b in self.budgets:
            b.validate()
        labels = [b.label for b in self.budgets]
        if len(set(labels)) != len(labels):
            raise ValueError(f"duplicate budget labels {labels}")
        if self.top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {self.top_k}")
        if num_units is not None:
            if num_units < 2:
                raise ValueError("the scope needs at least 2 projection units")
            n = self.num_plans(num_units)
            if n > self.max_plans:
                raise ValueError(
                    f"{n} plans exceed max_plans={self.max_plans}; narrow the families or "
                    "raise the limit explicitly"
                )


# --------------------------------------------------------------------------------------------
# Execution
# --------------------------------------------------------------------------------------------


def _ids(p: TokenizedPrompt) -> torch.Tensor:
    return torch.tensor([p.input_ids], dtype=torch.long)


def split_holdout(
    calibration: list[TokenizedPrompt], holdout: list[TokenizedPrompt]
) -> tuple[list[TokenizedPrompt], list[str]]:
    """Drop held-out prompts sharing an id or text hash with calibration; return kept, dropped."""
    ids = {p.prompt_id for p in calibration}
    hashes = {p.text_sha256 for p in calibration}
    kept, dropped = [], []
    for p in holdout:
        if p.prompt_id in ids or p.text_sha256 in hashes:
            dropped.append(p.prompt_id)
        else:
            kept.append(p)
    return kept, dropped


def rank_units(profile: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Most sensitive first by single-unit mean KL; ties (and NaN, ranked last) by unit order."""

    def key(r: dict[str, Any]) -> tuple[float, int, int]:
        kl = r["kl_mean"]
        k = -kl if isinstance(kl, float) and math.isfinite(kl) else math.inf
        return (k, r["layer_idx"], r["projection_order"])

    ranked = sorted(profile, key=key)
    return [{**r, "rank": i} for i, r in enumerate(ranked)]


def _profile(
    model: nn.Module,
    prompts: list[TokenizedPrompt],
    baseline: list[ForwardOutput],
    scope: tuple[ProjectionUnit, ...],
    base: NamedConfig,
    top_k: int,
) -> list[dict[str, Any]]:
    rows = []
    for u in scope:
        r = evaluate_plan(
            model,
            prompts,
            ExecutionPlan(f"profile.{u.label}", base),
            (u,),
            baseline,
            top_k,
        )
        unit = r["units"][0]
        rows.append(
            {
                "unit": u.label,
                "layer_idx": u.layer_idx,
                "projection": u.projection,
                "projection_order": u.projection_order,
                "config_label": base.label,
                "num_macs": unit["num_macs"],
                "kl_mean": r["logits"]["kl_mean"],
                "kl_max": r["logits"]["kl_max"],
                "logit_rel_l2": r["logits"]["logit_rel_l2"],
                "greedy_flip_count": r["logits"]["greedy_flip_count"],
                "injected_rel_l2": unit["injected_rel_l2"],
                "accumulation_rel_l2": unit["accumulation_rel_l2"],
                "quantization_rel_l2": unit["quantization_rel_l2"],
                "upstream_unchanged": r["upstream_unchanged"],
                "wall_plan_s": r["measured_wall_time_s"]["plan_total"],
            }
        )
    return rank_units(rows)


def _units_digest(units: list[str]) -> str:
    return hashlib.sha256(json.dumps(sorted(units)).encode()).hexdigest()[:16]


def _plan_row(
    result: dict[str, Any],
    family: str,
    kind: str,
    prompt_set: str,
    sweep: SelectiveSweep | None = None,
    k: int | None = None,
) -> dict[str, Any]:
    row = {
        "plan_id": result["plan_id"],
        "prompt_set": prompt_set,
        "family": family,
        "kind": kind,
        "sweep": sweep.label if sweep else None,
        "k": k,
        "base_config": result["base_config"],
        "upgrade_config": sweep.upgrade.label if sweep else None,
        "units_in_scope": result["units_in_scope"],
        "units_overridden": result["units_overridden"],
        "overridden_units": result["overridden_units"],
        "overridden_units_digest": _units_digest(result["overridden_units"]),
        "logits": result["logits"],
        "first_greedy_divergence_by_prompt": result[
            "first_greedy_divergence_by_prompt"
        ],
        "upstream_unchanged": result["upstream_unchanged"],
        "cost": result["cost"],
        "local_error": result["local_error"],
        "measured_wall_time_s": result["measured_wall_time_s"],
    }
    return row


def _family_plans(
    family: StrategyFamily,
    ranking: dict[str, list[dict[str, Any]]],
    spec: MitigationSpec,
    scope: tuple[ProjectionUnit, ...],
) -> list[tuple[ExecutionPlan, str, SelectiveSweep | None, int | None]]:
    by_label = {u.label: u for u in scope}
    plans: list[tuple[ExecutionPlan, str, SelectiveSweep | None, int | None]] = []
    for c in family.uniform:
        plans.append(
            (
                ExecutionPlan(f"{family.name}.uniform.{c.label}", c, (), c.description),
                "uniform",
                None,
                None,
            )
        )
    for s in family.sweeps:
        order = [by_label[r["unit"]] for r in ranking[s.base.label]]
        for k in spec.effective_ks(s, len(scope)):
            ups = tuple((u, s.upgrade) for u in order[:k])
            plans.append(
                (
                    ExecutionPlan(
                        f"{family.name}.selective.{s.label}.most{k}",
                        s.base,
                        ups,
                        f"{s.base.label} everywhere; the {k} most sensitive units use "
                        f"{s.upgrade.label}",
                    ),
                    "selective",
                    s,
                    k,
                )
            )
        for k in spec.effective_reverse_ks(s, len(scope)):
            ups = tuple((u, s.upgrade) for u in order[::-1][:k])
            plans.append(
                (
                    ExecutionPlan(
                        f"{family.name}.reverse.{s.label}.least{k}",
                        s.base,
                        ups,
                        f"Control: the {k} least sensitive units use {s.upgrade.label}",
                    ),
                    "reverse_control",
                    s,
                    k,
                )
            )
    return plans


def _metric_view(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "plan_id": row["plan_id"],
        "kl_mean": row["logits"]["kl_mean"],
        "greedy_flip_rate": row["logits"]["greedy_flip_rate"],
        **{a: row["cost"][a] for a in COST_AXES},
    }


def run_mitigation(
    model: nn.Module,
    scope: tuple[ProjectionUnit, ...],
    calibration: list[TokenizedPrompt],
    holdout: list[TokenizedPrompt],
    spec: MitigationSpec,
) -> dict[str, Any]:
    """Run the v0.5 experiment (module docstring) and return JSON-ready results."""
    if not calibration:
        raise ValueError("At least one calibration prompt is required")
    if model.training:
        raise RuntimeError("Model must be in eval mode (call model.eval())")
    spec.validate(len(scope))
    holdout, dropped = split_holdout(calibration, holdout)

    base_cal = [run_forward(model, _ids(p)) for p in calibration]
    det = check_agreement(
        base_cal, [run_forward(model, _ids(p)) for p in calibration], atol=0.0
    )
    det.pop("per_prompt")
    base_hold = [run_forward(model, _ids(p)) for p in holdout]
    det_hold = None
    if holdout:
        det_hold = check_agreement(
            base_hold, [run_forward(model, _ids(p)) for p in holdout], atol=0.0
        )
        det_hold.pop("per_prompt")
    control = run_plan_control(model, calibration, scope, base_cal)
    valid = (
        det["passed"] and control["passed"] and (det_hold is None or det_hold["passed"])
    )

    results: dict[str, Any] = {
        "scope": [u.label for u in scope],
        "holdout_prompts_dropped_as_overlapping": dropped,
        "determinism_check": det,
        "holdout_determinism_check": det_hold,
        "control_check": control,
        "repeat_check": None,
        "sensitivity": {},
        "plans": [],
        "unit_metrics": [],
        "frontiers": {},
        "selections": [],
        "skipped": [],
        "dropped_ks": {},
    }
    if not valid:
        results["skipped"].append(
            "all plans: baseline not deterministic or plan control did not match baseline"
        )
        return results

    def run(
        plan: ExecutionPlan, prompts: list[TokenizedPrompt], base: list[ForwardOutput]
    ):  # type: ignore[no-untyped-def]
        return evaluate_plan(model, prompts, plan, scope, base, spec.top_k)

    if spec.include_floor:
        r = run(
            ExecutionPlan("reference.uniform.fp32_fp64acc", FLOOR_CONFIG),
            calibration,
            base_cal,
        )
        results["plans"].append(_plan_row(r, "reference", "noise_floor", "calibration"))

    for family in spec.families:
        ranking: dict[str, list[dict[str, Any]]] = {}
        for s in family.sweeps:
            if s.base.label not in ranking:
                ranking[s.base.label] = _profile(
                    model, calibration, base_cal, scope, s.base, spec.top_k
                )
            dropped_ks = sorted(
                set(s.ks + s.reverse_ks)
                - set(
                    spec.effective_ks(s, len(scope))
                    + spec.effective_reverse_ks(s, len(scope))
                )
            )
            if dropped_ks:
                results["dropped_ks"][f"{family.name}.{s.label}"] = dropped_ks
        results["sensitivity"][family.name] = ranking

        planned = _family_plans(family, ranking, spec, scope)
        rows = {}
        for plan, kind, sweep, k in planned:
            first = results["repeat_check"] is None
            r = evaluate_plan(
                model,
                calibration,
                plan,
                scope,
                base_cal,
                spec.top_k,
                keep_outputs=first,
            )
            if first:
                # Same plan, same prompt, fresh hooks: must reproduce the first run bitwise.
                again = evaluate_plan(
                    model, calibration[:1], plan, scope, base_cal[:1], spec.top_k, True
                )["_outputs"][0]
                diff = compare_forward_outputs(r.pop("_outputs")[0], again)
                results["repeat_check"] = {
                    "plan_id": plan.plan_id,
                    "prompt_id": calibration[0].prompt_id,
                    "tolerance": 0.0,
                    **diff,
                    "passed": diff["logits_max_abs_diff"] == 0.0
                    and diff["hidden_max_abs_diff"] == 0.0,
                }
            row = _plan_row(r, family.name, kind, "calibration", sweep, k)
            rows[plan.plan_id] = (plan, row)
            results["plans"].append(row)
            results["unit_metrics"] += [
                {"plan_id": plan.plan_id, **u} for u in r["units"]
            ]

        views = [_metric_view(row) for _, row in rows.values()]
        frontiers = {}
        for axis in family.cost_axes:
            mask = pareto_front([(v[axis], v["kl_mean"]) for v in views])
            frontiers[axis] = [
                v["plan_id"] for v, m in zip(views, mask, strict=True) if m
            ]
        results["frontiers"][family.name] = frontiers

        primary = family.cost_axes[0]
        selected: dict[str, dict[str, Any] | None] = {}
        for b in spec.budgets:
            pick = cheapest_within_budget(views, b, primary)
            selected[b.label] = dict(pick) if pick is not None else None

        # Held-out validation of the primary frontier and every selection.
        to_validate = list(frontiers[primary]) + [
            p["plan_id"] for p in selected.values() if p is not None
        ]
        hold_rows: dict[str, dict[str, Any]] = {}
        if holdout:
            for pid in dict.fromkeys(to_validate):
                plan, cal_row = rows[pid]
                r = run(plan, holdout, base_hold)
                sweep = next(
                    (s for s in family.sweeps if s.label == cal_row["sweep"]), None
                )
                hrow = _plan_row(
                    r, family.name, cal_row["kind"], "holdout", sweep, cal_row["k"]
                )
                hold_rows[pid] = hrow
                results["plans"].append(hrow)

        for b in spec.budgets:
            pick = selected[b.label]
            entry: dict[str, Any] = dict.fromkeys(SELECTION_FIELDS)
            entry |= {
                "family": family.name,
                "budget": b.label,
                "max_kl_mean": b.max_kl_mean,
                "max_flip_rate": b.max_flip_rate,
                "cost_axis": primary,
                "plan_id": None if pick is None else pick["plan_id"],
            }
            if pick is not None:
                entry |= {
                    "cost": pick[primary],
                    "kl_mean": pick["kl_mean"],
                    "greedy_flip_rate": pick["greedy_flip_rate"],
                }
                h = hold_rows.get(pick["plan_id"])
                if h is not None:
                    hv = _metric_view(h)
                    entry |= {
                        "holdout_kl_mean": hv["kl_mean"],
                        "holdout_greedy_flip_rate": hv["greedy_flip_rate"],
                        "holdout_satisfied": b.satisfied_by(hv),
                    }
            results["selections"].append(entry)

    if spec.include_floor and holdout:
        r = run(
            ExecutionPlan("reference.uniform.fp32_fp64acc", FLOOR_CONFIG),
            holdout,
            base_hold,
        )
        results["plans"].append(_plan_row(r, "reference", "noise_floor", "holdout"))
    return results


# --------------------------------------------------------------------------------------------
# Manifest
# --------------------------------------------------------------------------------------------


def _named(c: NamedConfig) -> dict[str, Any]:
    return {
        "label": c.label,
        "description": c.description,
        "config": asdict(c.config),
        "summary": config_summary(c.config),
    }


def build_mitigation_manifest(
    *,
    model: nn.Module,
    model_id: str,
    requested_revision: str | None,
    resolved_revision: str | None,
    model_dtype: str,
    device: str,
    calibration: list[TokenizedPrompt],
    holdout: list[TokenizedPrompt],
    max_seq_len: int,
    scope: tuple[ProjectionUnit, ...],
    total_units: int,
    spec: MitigationSpec,
    seed: int,
    deterministic_algorithms: bool,
    tokenizer_info: dict[str, Any],
) -> dict[str, Any]:
    """Everything needed to reproduce the experiment. Raw prompt text only if retained."""
    return {
        "schema_version": SCHEMA_VERSION,
        "experiment": "mitigation",
        "systolic_drift_version": package_version(),
        "git": git_state(),
        "environment": environment_metadata(device, deterministic_algorithms),
        "model": model_metadata(
            model=model,
            model_id=model_id,
            requested_revision=requested_revision,
            resolved_revision=resolved_revision,
            model_dtype=model_dtype,
            tokenizer_info=tokenizer_info,
        ),
        "workload": {
            "evaluation": "teacher_forced",
            "batch_size": 1,
            "padding": "none (one sequence per forward pass)",
            "use_cache": False,
            "max_seq_len": max_seq_len,
            "prompt_text_stored": any(
                p.text is not None for p in (*calibration, *holdout)
            ),
            "calibration_prompts": prompt_records(calibration),
            "holdout_prompts": prompt_records(holdout),
        },
        "scope": {
            "units": [u.label for u in scope],
            "num_units": len(scope),
            "total_decoder_projections": total_units,
            "full_decoder_coverage": len(scope) == total_units,
            "not_emulated": "attention score/value products, norms, embeddings, LM head, and "
            "any decoder projection outside the scope run in the baseline backend",
        },
        "references": {
            "behavioural": (
                f"baseline: unmodified model forward pass on {device} in {model_dtype} "
                "(not mathematically exact)"
            ),
            "projection_local": (
                "per unit, on that unit's actual (possibly perturbed) input: FP64 product of the "
                "quantised operands (accumulation error) and of the unquantised operands "
                "(quantisation error)"
            ),
            "cost": "analytical counts from systolic_drift.cost (not simulated cycles, not "
            "measured runtime or energy)",
        },
        "spec": {
            "families": [
                {
                    "name": f.name,
                    "description": f.description,
                    "cost_axes": list(f.cost_axes),
                    "uniform": [_named(c) for c in f.uniform],
                    "sweeps": [
                        {
                            "label": s.label,
                            "base": s.base.label,
                            "upgrade": s.upgrade.label,
                            "ks": list(spec.effective_ks(s, len(scope))),
                            "reverse_ks": list(
                                spec.effective_reverse_ks(s, len(scope))
                            ),
                            "upgrade_config": _named(s.upgrade),
                        }
                        for s in f.sweeps
                    ],
                }
                for f in spec.families
            ],
            "noise_floor": _named(FLOOR_CONFIG) if spec.include_floor else None,
            "budgets": [asdict(b) for b in spec.budgets],
            "ranking": "single-unit mean KL on calibration prompts, descending; ties by layer "
            "then projection order",
            "top_k": spec.top_k,
            "max_plans": spec.max_plans,
            "num_plans_calibration": spec.num_plans(len(scope)),
            "notes": spec.notes,
        },
        "seed": seed,
    }
