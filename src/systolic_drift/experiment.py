"""Model-level numerical impact experiment (v0.2): baseline, control and intervention executions.

For each prompt (batch size 1, teacher-forced, no KV cache) and each target projection:

1. ``baseline``: the unmodified model, no hooks. Run twice to check run-to-run determinism.
2. ``control``: a hook captures the projection input/output and returns a host round-trip copy
   of the original output through the same restore path used by interventions. Its logits and
   hidden states must match the baseline within ``control_atol`` before any intervention at that
   target is interpreted.
3. ``intervention``: the projection output is replaced with the SystolicDrift result (plus bias),
   and the rest of the model runs normally.

Interventions at a target whose control fails, or in an experiment whose baseline is not
reproducible, are recorded as skipped and never reported as SystolicDrift effects.
"""

import hashlib
import json
import platform
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from systolic_drift.emulator import EmulatorConfig, MatmulEmulator, config_summary
from systolic_drift.intervention import InterventionMode, LinearIntervention
from systolic_drift.metrics import relative_l2_error
from systolic_drift.model_metrics import (
    activation_profile,
    compare_logits,
    first_divergence_position,
    projection_error_budget,
    propagation_ratio,
    top_k_indices,
)
from systolic_drift.runtime import (
    PROJECTION_PATHS,
    ForwardOutput,
    ProjectionTarget,
    hidden_state_label,
    num_decoder_layers,
    resolve_projection,
    run_forward,
)
from systolic_drift.simulator import SystolicArraySimulator, SystolicConfig

SCHEMA_VERSION = "0.2"


@dataclass(frozen=True)
class NamedConfig:
    """A labelled SystolicDrift arithmetic configuration and what it is meant to isolate."""

    label: str
    config: SystolicConfig | EmulatorConfig
    description: str


def _cfg(
    input_dtype: str, acc_dtype: str, dataflow: str = "weight_stationary"
) -> SystolicConfig:
    return SystolicConfig(
        array_rows=16,
        array_cols=16,
        dataflow=dataflow,  # type: ignore[arg-type]
        loop_order="M-N-K",
        input_dtype=input_dtype,
        acc_dtype=acc_dtype,
    )


DEFAULT_CONFIGS: tuple[NamedConfig, ...] = (
    NamedConfig(
        "fp32in_fp64acc_ws",
        _cfg("fp32", "fp64"),
        "High-precision injection: FP32 operands (a no-op for an FP32 model), FP64 accumulation. "
        "Measures sensitivity to replacing the backend's FP32 result with a more accurate one "
        "(the injection noise floor).",
    ),
    NamedConfig(
        "bf16in_fp32acc_ws",
        _cfg("bf16", "fp32"),
        "BF16 operand quantisation, FP32 accumulation. Versus the noise floor: input "
        "quantisation (accumulator FP64 to FP32 is a second-order change).",
    ),
    NamedConfig(
        "bf16in_bf16acc_ws",
        _cfg("bf16", "bf16"),
        "BF16 operands, BF16 accumulation, chunked K reduction (K tile 16). Versus "
        "bf16in_fp32acc_ws: accumulator precision only.",
    ),
    NamedConfig(
        "bf16in_bf16acc_os_seq",
        _cfg("bf16", "bf16", "output_stationary"),
        "BF16 operands, BF16 accumulation, sequential full-K reduction (OS M-N-K). Versus "
        "bf16in_bf16acc_ws: reduction order only.",
    ),
    NamedConfig(
        "fp8e4m3in_fp32acc_ws",
        _cfg("fp8_e4m3", "fp32"),
        "Unscaled FP8 E4M3 operand quantisation (saturating, no per-tensor or block scale), FP32 "
        "accumulation. Versus bf16in_fp32acc_ws: input format only.",
    ),
)


@dataclass(frozen=True)
class TokenizedPrompt:
    """One teacher-forced input sequence. ``text`` is only kept when explicitly requested."""

    prompt_id: str
    input_ids: tuple[int, ...]
    text_sha256: str
    text: str | None = None


@dataclass(frozen=True)
class ExperimentSpec:
    """What to intervene on and how. Resource limits are enforced in ``validate``."""

    layers: tuple[int, ...]
    projections: tuple[str, ...]
    configs: tuple[NamedConfig, ...] = DEFAULT_CONFIGS
    top_k: int = 5
    control_atol: float = 0.0
    repeat_check: bool = True
    max_interventions: int = 64
    notes: dict[str, Any] = field(default_factory=dict)

    @property
    def num_interventions(self) -> int:
        return len(self.layers) * len(self.projections) * len(self.configs)

    def validate(self, num_layers: int | None = None) -> None:
        if not self.layers or not self.projections or not self.configs:
            raise ValueError("layers, projections and configs must all be non-empty")
        if len(set(self.layers)) != len(self.layers):
            raise ValueError(f"Duplicate layers in {self.layers}")
        for p in self.projections:
            if p not in PROJECTION_PATHS:
                raise ValueError(
                    f"Unknown projection '{p}'; supported: {tuple(PROJECTION_PATHS)}"
                )
        if len(set(self.projections)) != len(self.projections):
            raise ValueError(f"Duplicate projections in {self.projections}")
        labels = [c.label for c in self.configs]
        if len(set(labels)) != len(labels):
            raise ValueError(f"Duplicate config labels in {labels}")
        for c in self.configs:
            if isinstance(c.config, EmulatorConfig):
                MatmulEmulator(c.config)  # raises on invalid formats or accumulators
                continue
            if not c.config.quantize_inputs:
                raise ValueError(f"Config '{c.label}': quantize_inputs must be True")
            SystolicArraySimulator(
                c.config
            )  # raises ValueError on invalid dtype/dataflow/tile
        if self.top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {self.top_k}")
        if self.control_atol < 0:
            raise ValueError(f"control_atol must be >= 0, got {self.control_atol}")
        if self.num_interventions > self.max_interventions:
            raise ValueError(
                f"{self.num_interventions} interventions exceed max_interventions="
                f"{self.max_interventions}; narrow the sweep or raise the limit explicitly"
            )
        if num_layers is not None:
            bad = [i for i in self.layers if not (0 <= i < num_layers)]
            if bad:
                raise ValueError(
                    f"Layers {bad} out of range [0, {num_layers - 1}]: the model has {num_layers} "
                    f"decoder layers, valid values are 0 to {num_layers - 1}"
                )


# --------------------------------------------------------------------------------------------
# Prompts
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Prompt:
    prompt_id: str
    text: str


def load_prompts_jsonl(path: Path) -> list[Prompt]:
    """Read ``{"id": str, "text": str}`` records, one per line. Blank lines are ignored."""
    prompts: list[Prompt] = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON ({exc})") from exc
            if not isinstance(rec, dict) or not isinstance(rec.get("id"), str):
                # Malformed file content is a data error, not a programming type error.
                raise ValueError(  # noqa: TRY004
                    f"{path}:{lineno}: each record needs a string 'id'"
                )
            if not isinstance(rec.get("text"), str) or not rec["text"]:
                raise ValueError(
                    f"{path}:{lineno}: each record needs a non-empty string 'text'"
                )
            prompts.append(Prompt(rec["id"], rec["text"]))
    if not prompts:
        raise ValueError(f"{path}: no prompts found")
    ids = [p.prompt_id for p in prompts]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate prompt ids")
    return prompts


def tokenize_prompts(
    tokenizer: Any,
    prompts: list[Prompt],
    max_seq_len: int,
    store_text: bool = False,
) -> list[TokenizedPrompt]:
    """Tokenise each prompt separately (no padding), truncating to ``max_seq_len`` tokens."""
    if max_seq_len < 1:
        raise ValueError(f"max_seq_len must be >= 1, got {max_seq_len}")
    out = []
    for p in prompts:
        ids = tokenizer(p.text, add_special_tokens=True)["input_ids"][:max_seq_len]
        if not ids:
            raise ValueError(f"Prompt '{p.prompt_id}' produced no tokens")
        out.append(
            TokenizedPrompt(
                prompt_id=p.prompt_id,
                input_ids=tuple(int(i) for i in ids),
                text_sha256=hashlib.sha256(p.text.encode("utf-8")).hexdigest(),
                text=p.text if store_text else None,
            )
        )
    return out


# --------------------------------------------------------------------------------------------
# Execution
# --------------------------------------------------------------------------------------------


def _ids_tensor(prompt: TokenizedPrompt) -> torch.Tensor:
    return torch.tensor([prompt.input_ids], dtype=torch.long)


def _max_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        return float("inf")
    return float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))


def compare_forward_outputs(
    reference: ForwardOutput, candidate: ForwardOutput
) -> dict[str, float]:
    """Max absolute differences in logits and in any hidden state between two executions."""
    if len(reference.hidden_states) != len(candidate.hidden_states):
        hidden = float("inf")
    else:
        hidden = max(
            _max_abs_diff(r, c)
            for r, c in zip(
                reference.hidden_states, candidate.hidden_states, strict=True
            )
        )
    return {
        "logits_max_abs_diff": _max_abs_diff(reference.logits, candidate.logits),
        "hidden_max_abs_diff": hidden,
    }


def check_agreement(
    references: list[ForwardOutput],
    candidates: list[ForwardOutput],
    atol: float,
) -> dict[str, Any]:
    """Per-prompt agreement of two executions; ``passed`` requires every diff to be <= atol."""
    if len(references) != len(candidates):
        raise ValueError(
            f"{len(references)} references vs {len(candidates)} candidates"
        )
    per_prompt = [
        compare_forward_outputs(r, c)
        for r, c in zip(references, candidates, strict=True)
    ]
    worst_logits = max(d["logits_max_abs_diff"] for d in per_prompt)
    worst_hidden = max(d["hidden_max_abs_diff"] for d in per_prompt)
    return {
        "atol": atol,
        "passed": bool(worst_logits <= atol and worst_hidden <= atol),
        "logits_max_abs_diff": worst_logits,
        "hidden_max_abs_diff": worst_hidden,
        "per_prompt": per_prompt,
    }


def _hooked_forward(
    iv: LinearIntervention, model: nn.Module, prompt: TokenizedPrompt
) -> tuple[ForwardOutput, Any]:
    with iv.attached():
        out = run_forward(model, _ids_tensor(prompt))
    if len(iv.records) != 1:
        raise RuntimeError(
            f"'{iv.module_name}' was called {len(iv.records)} times in one forward pass; "
            "v0.2 supports projections that execute exactly once per forward"
        )
    record = iv.records[0]
    expected_rows = len(prompt.input_ids)
    if record.activation.shape[0] != expected_rows:
        raise RuntimeError(
            f"Captured {record.activation.shape[0]} rows for a {expected_rows}-token prompt"
        )
    iv.clear()
    return out, record


def _run_control(
    model: nn.Module,
    target: ProjectionTarget,
    prompts: list[TokenizedPrompt],
    baseline: list[ForwardOutput],
    atol: float,
) -> dict[str, Any]:
    iv = LinearIntervention(
        target.module, InterventionMode.CONTROL, module_name=target.module_name
    )
    outs, replay_exact = [], True
    for p in prompts:
        out, rec = _hooked_forward(iv, model, p)
        outs.append(out)
        replay_exact &= bool(
            np.array_equal(rec.replacement_output, rec.original_output)
        )
    check = check_agreement(baseline, outs, atol)
    check["replay_bitwise_exact"] = replay_exact
    check["passed"] = bool(check["passed"] and replay_exact)
    return check


_CONSTANT_STAT_KEYS = ("effective_group_size", "chunks_per_output", "adds_per_mac")


def _stats_dict(stats: Any) -> dict[str, Any]:
    return dict(stats) if isinstance(stats, dict) else asdict(stats)


def _sum_stats(records: list[Any]) -> dict[str, Any]:
    """Sum integer counts over the per-prompt matmuls; keep descriptive fields from the first.

    For the systolic simulator these are simulated cycles and resource counts; for the v0.4
    accumulator models they are analytical operation counts (never cycles or measured time).
    Per-matmul constants such as the alignment group size are kept, not summed.
    """
    first = _stats_dict(records[0].sim_stats)
    all_stats = [_stats_dict(r.sim_stats) for r in records]
    out: dict[str, Any] = {}
    for k, v in first.items():
        if isinstance(v, bool) or not isinstance(v, int) or k in _CONSTANT_STAT_KEYS:
            out[k] = list(v) if isinstance(v, tuple) else v
        else:
            out[k] = int(sum(s[k] for s in all_stats))
    out["num_matmuls"] = len(records)
    return out


def _run_intervention(
    model: nn.Module,
    target: ProjectionTarget,
    named: NamedConfig,
    prompts: list[TokenizedPrompt],
    baseline: list[ForwardOutput],
    num_layers: int,
    top_k: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[ForwardOutput]]:
    iv = LinearIntervention(
        target.module, InterventionMode.INTERVENTION, named.config, target.module_name
    )
    outs: list[ForwardOutput] = []
    records = []
    per_prompt: list[dict[str, Any]] = []
    for p, base in zip(prompts, baseline, strict=True):
        out, rec = _hooked_forward(iv, model, p)
        outs.append(out)
        records.append(rec)
        cmp = compare_logits(base.logits, out.logits, k=top_k)
        test_top = top_k_indices(out.logits, top_k)
        per_prompt.append(
            {
                "prompt_id": p.prompt_id,
                "first_greedy_divergence_position": first_divergence_position(
                    base.logits, out.logits
                ),
                **cmp.summary(),
                "positions": [
                    {
                        "position": t,
                        "kl": float(cmp.kl[t]),
                        "logit_rel_l2": float(cmp.position_rel_l2[t]),
                        "ref_top1_margin": float(cmp.ref_margin[t]),
                        "greedy_flip": bool(cmp.flips[t]),
                        "ref_argmax": int(cmp.ref_argmax[t]),
                        "test_argmax": int(cmp.test_argmax[t]),
                        f"top{top_k}_overlap": float(cmp.top_k_overlap[t]),
                        f"test_top{top_k}_ids": test_top[t].tolist(),
                        f"test_top{top_k}_logits": out.logits[t, test_top[t]].tolist(),
                    }
                    for t in range(len(p.input_ids))
                ],
            }
        )

    cat = np.concatenate
    activation = cat([r.activation for r in records])
    emulated = isinstance(named.config, EmulatorConfig)
    budget = projection_error_budget(
        activation=activation,
        weight_t=iv.weight_t,
        bias=iv.bias_host,
        simulated_matmul=cat([r.simulated_matmul for r in records]),
        original_output=cat([r.original_output for r in records]),
        replacement_output=cat([r.replacement_output for r in records]),
        input_dtype=None if emulated else named.config.input_dtype,  # type: ignore[union-attr]
        quantized_reference=(
            cat([r.quantized_reference for r in records]) if emulated else None
        ),
    )
    logits_cmp = compare_logits(
        cat([b.logits for b in baseline]), cat([o.logits for o in outs]), k=top_k
    )
    logit_summary = logits_cmp.summary()

    propagation = []
    for i in range(num_layers + 1):
        ref_h = cat([b.hidden_states[i] for b in baseline])
        test_h = cat([o.hidden_states[i] for o in outs])
        propagation.append(
            {
                "hidden_state_index": i,
                "location": hidden_state_label(i, num_layers),
                "rel_l2": relative_l2_error(test_h, ref_h),
                "max_abs": _max_abs_diff(test_h, ref_h),
            }
        )
    # hidden_states[i] for i <= layer_idx is computed before the intervened layer runs.
    upstream_diff = max(p["max_abs"] for p in propagation[: target.layer_idx + 1])

    injected = budget["injected_perturbation"]["rel_l2"]
    flips = [pp["first_greedy_divergence_position"] for pp in per_prompt]
    row: dict[str, Any] = {
        "status": "ok",
        "layer_idx": target.layer_idx,
        "projection": target.projection,
        "module_name": target.module_name,
        "config_label": named.label,
        "config": asdict(named.config),
        "shape_m": int(activation.shape[0]),
        "shape_k": int(iv.in_features),
        "shape_n": int(iv.out_features),
        "has_bias": iv.bias_host is not None,
        "activation_profile": activation_profile(activation),
        "projection_error": budget,
        "logits": logit_summary,
        "propagation_ratio": propagation_ratio(logit_summary["logit_rel_l2"], injected),
        "propagation_ratio_numerator_logit_rel_l2": logit_summary["logit_rel_l2"],
        "propagation_ratio_denominator_injected_rel_l2": injected,
        "first_greedy_divergence_by_prompt": dict(
            zip([p.prompt_id for p in prompts], flips, strict=True)
        ),
        "upstream_hidden_max_abs_diff": upstream_diff,
        "upstream_unchanged": upstream_diff == 0.0,
        "hidden_state_propagation": propagation,
        "simulated_cost": _sum_stats(records),
        "measured_wall_time_s": {
            "baseline_forward_total": float(sum(b.wall_time_s for b in baseline)),
            "intervention_forward_total": float(sum(o.wall_time_s for o in outs)),
            "simulator_emulation_total": float(sum(r.sim_wall_time_s for r in records)),
        },
    }
    return row, per_prompt, outs


def _skipped_row(
    target: ProjectionTarget, named: NamedConfig, reason: str
) -> dict[str, Any]:
    return {
        "status": "skipped",
        "skip_reason": reason,
        "layer_idx": target.layer_idx,
        "projection": target.projection,
        "module_name": target.module_name,
        "config_label": named.label,
        "config": asdict(named.config),
    }


def run_model_impact(
    model: nn.Module,
    prompts: list[TokenizedPrompt],
    spec: ExperimentSpec,
) -> dict[str, Any]:
    """Run baseline, determinism, control and intervention executions; return JSON-ready results.

    The model must be a supported Llama-family causal LM in eval mode. Inference only.
    """
    if not prompts:
        raise ValueError("At least one prompt is required")
    num_layers = num_decoder_layers(model)
    spec.validate(num_layers)
    targets = [
        resolve_projection(model, i, p) for i in spec.layers for p in spec.projections
    ]

    baseline = [run_forward(model, _ids_tensor(p)) for p in prompts]
    repeat = [run_forward(model, _ids_tensor(p)) for p in prompts]
    determinism = check_agreement(baseline, repeat, atol=0.0)
    del repeat

    reference_topk = []
    for p, b in zip(prompts, baseline, strict=True):
        idx = top_k_indices(b.logits, spec.top_k)
        reference_topk.append(
            {
                "prompt_id": p.prompt_id,
                "num_tokens": len(p.input_ids),
                f"ref_top{spec.top_k}_ids": idx.tolist(),
                f"ref_top{spec.top_k}_logits": np.take_along_axis(
                    b.logits, idx, 1
                ).tolist(),
            }
        )

    controls: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    repeat_check: dict[str, Any] | None = None

    for target in targets:
        control = _run_control(model, target, prompts, baseline, spec.control_atol)
        controls.append({"module_name": target.module_name, **control})
        for named in spec.configs:
            if not determinism["passed"]:
                rows.append(
                    _skipped_row(target, named, "baseline not run-to-run deterministic")
                )
                continue
            if not control["passed"]:
                rows.append(
                    _skipped_row(target, named, "control did not match baseline")
                )
                continue
            row, per_prompt, outs = _run_intervention(
                model, target, named, prompts, baseline, num_layers, spec.top_k
            )
            row["intervention_id"] = (
                f"L{target.layer_idx}.{target.projection}.{named.label}"
            )
            rows.append(row)
            details.append(
                {"intervention_id": row["intervention_id"], "prompts": per_prompt}
            )
            if spec.repeat_check and repeat_check is None:
                iv = LinearIntervention(
                    target.module,
                    InterventionMode.INTERVENTION,
                    named.config,
                    target.module_name,
                )
                again, _ = _hooked_forward(iv, model, prompts[0])
                diff = compare_forward_outputs(outs[0], again)
                repeat_check = {
                    "intervention_id": row["intervention_id"],
                    "prompt_id": prompts[0].prompt_id,
                    "tolerance": 0.0,
                    **diff,
                    "passed": diff["logits_max_abs_diff"] == 0.0
                    and diff["hidden_max_abs_diff"] == 0.0,
                }
            del outs

    return {
        "num_layers": num_layers,
        "determinism_check": determinism,
        "control_checks": controls,
        "intervention_repeat_check": repeat_check,
        "interventions": rows,
        "reference_topk": reference_topk,
        "per_prompt_details": details,
    }


# --------------------------------------------------------------------------------------------
# Manifest
# --------------------------------------------------------------------------------------------


def package_version() -> str:
    try:
        return metadata.version("systolic-drift")
    except metadata.PackageNotFoundError:
        return "unknown"


def git_state() -> dict[str, Any]:
    cwd = Path(__file__).resolve().parent

    def git(*args: str) -> str | None:
        try:
            res = subprocess.run(
                ["git", *args],
                cwd=cwd,
                capture_output=True,
                text=True,
                check=False,
                timeout=10,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        return res.stdout.strip() if res.returncode == 0 else None

    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain")
    if status is None:
        return {"commit": commit, "dirty": None, "dirty_paths": None}
    # Paths with uncommitted changes, so a dirty manifest says what differed from `commit`.
    # Result directories are outputs rather than code, so they are not listed.
    # The helper strips the output, so the first line may have lost its leading space;
    # split on whitespace instead of slicing a fixed column.
    paths = sorted(
        line.split(maxsplit=1)[1].split(" -> ")[-1].strip('"')
        for line in status.splitlines()
        if len(line.split(maxsplit=1)) == 2
    )
    paths = [p for p in paths if not p.startswith("results/")]
    return {"commit": commit, "dirty": bool(status), "dirty_paths": paths[:50]}


def environment_metadata(device: str, deterministic_algorithms: bool) -> dict[str, Any]:
    """Software and backend versions relevant to numerical reproducibility."""
    import transformers

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "numpy": np.__version__,
        "torch_num_threads": torch.get_num_threads(),
        "deterministic_algorithms": deterministic_algorithms,
        "device": device,
        "mps_available": bool(torch.backends.mps.is_available()),
    }


def model_metadata(
    *,
    model: nn.Module,
    model_id: str,
    requested_revision: str | None,
    resolved_revision: str | None,
    model_dtype: str,
    tokenizer_info: dict[str, Any],
) -> dict[str, Any]:
    """Model identity, revision and the architecture fields that shape the computation."""
    cfg = model.config  # type: ignore[union-attr]
    return {
        "model_id": model_id,
        "requested_revision": requested_revision,
        "resolved_revision": resolved_revision,
        "model_type": getattr(cfg, "model_type", None),
        "dtype": model_dtype,
        "num_hidden_layers": getattr(cfg, "num_hidden_layers", None),
        "hidden_size": getattr(cfg, "hidden_size", None),
        "intermediate_size": getattr(cfg, "intermediate_size", None),
        "vocab_size": getattr(cfg, "vocab_size", None),
        "tie_word_embeddings": getattr(cfg, "tie_word_embeddings", None),
        "attn_implementation": getattr(cfg, "_attn_implementation", None),
        "tokenizer": tokenizer_info,
    }


def prompt_records(prompts: list[TokenizedPrompt]) -> list[dict[str, Any]]:
    """Prompt ids, hashes and token ids; raw text only if it was explicitly retained."""
    return [
        {
            "prompt_id": p.prompt_id,
            "text_sha256": p.text_sha256,
            "num_tokens": len(p.input_ids),
            "input_ids": list(p.input_ids),
            **({"text": p.text} if p.text is not None else {}),
        }
        for p in prompts
    ]


def build_manifest(
    *,
    model: nn.Module,
    model_id: str,
    requested_revision: str | None,
    resolved_revision: str | None,
    model_dtype: str,
    device: str,
    prompts: list[TokenizedPrompt],
    max_seq_len: int,
    spec: ExperimentSpec,
    seed: int,
    deterministic_algorithms: bool,
    tokenizer_info: dict[str, Any],
) -> dict[str, Any]:
    """Everything needed to reproduce the experiment. Raw prompt text only if it was retained."""
    return {
        "schema_version": SCHEMA_VERSION,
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
            "prompt_text_stored": any(p.text is not None for p in prompts),
            "prompts": prompt_records(prompts),
        },
        "references": {
            "behavioural": (
                f"baseline: unmodified model forward pass on {device} in {model_dtype} "
                "(not mathematically exact)"
            ),
            "projection_local": (
                "FP64 NumPy matmul of the captured activation and weight, unquantised "
                "(ref_exact) and after one-time quantisation to the config input_dtype "
                "(ref_quantized)"
            ),
        },
        "spec": {
            "layers": list(spec.layers),
            "projections": list(spec.projections),
            "configs": [
                {
                    "label": c.label,
                    "description": c.description,
                    "kind": type(c.config).__name__,
                    "config": asdict(c.config),
                    "summary": config_summary(c.config),
                }
                for c in spec.configs
            ],
            "top_k": spec.top_k,
            "control_atol": spec.control_atol,
            "repeat_check": spec.repeat_check,
            "max_interventions": spec.max_interventions,
            "notes": spec.notes,
        },
        "seed": seed,
    }


def experiment_id(manifest: dict[str, Any], when: datetime | None = None) -> str:
    """``<UTC timestamp>_<8-hex hash of the reproducibility-relevant manifest fields>``."""
    when = when or datetime.now(timezone.utc)
    key = {k: manifest[k] for k in ("model", "workload", "spec", "seed")}
    digest = hashlib.sha256(
        json.dumps(key, sort_keys=True, default=str).encode()
    ).hexdigest()
    return f"{when.strftime('%Y%m%dT%H%M%SZ')}_{digest[:8]}"
