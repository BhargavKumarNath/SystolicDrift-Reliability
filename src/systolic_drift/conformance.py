"""Teacher-forced log-probability conformance between execution paths (v1.0 Runtime).

Question: when two execution paths score **identical token sequences with identical weights**,
how far apart are their per-token log-probabilities, and what importance ratio does that imply?
In RL pipelines the rollout engine and the trainer compute log-probabilities on different
paths (for example incremental decode with a KV cache versus one full prefill, or a different
dtype or backend). This module measures that *numerical execution mismatch* only. It does not
model a stale policy or asynchronous rollouts: both paths use the same weights at the same time.

An :class:`ExecutionPath` fixes four controlled variables:

* ``device``: ``cpu`` or ``mps``;
* ``dtype``: the model parameter dtype (``float32``, ``bfloat16``, ``float16``);
* ``prefill_chunk``: ``None`` runs one forward pass over the whole sequence without a KV cache
  (the trainer path of v0.2); ``N`` runs the sequence through a ``DynamicCache`` in chunks of
  ``N`` tokens (``N = 1`` is token-by-token incremental decode, the rollout-engine pattern);
* ``emulate``: optional SystolicDrift configuration label applied **uniformly to every decoder
  projection** through the v0.2 ``LinearIntervention`` hook (full forward and float32 only).
  This is software emulation, not execution on the emulated hardware.

For every scored position ``t`` (predicting token ``t + 1``):
``delta_t = logp_ref(t) - logp_cand(t)`` and ``ratio_t = exp(logp_cand(t) - logp_ref(t))``,
both from float64 log-softmax of the float32 host copies of the logits.

Validity gate: each path is executed twice. A comparison is interpreted only if both of its
paths reproduce their logits bitwise (run-to-run determinism); otherwise it is reported with
``valid = false`` and the reason.

Memory: one model is resident at a time. The reference logits of every sequence are kept on the
host (``sum(T_i) * V`` float32 values, bounded by ``max_host_logit_elements``); paths are grouped
by ``(device, dtype)`` so each model is loaded once. Inference only.
"""

import gc
import time
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
from torch import nn

from systolic_drift.batching import run_chunked_prefill
from systolic_drift.config_sets import CONFIG_SETS
from systolic_drift.errors import UsageError
from systolic_drift.experiment import NamedConfig, TokenizedPrompt
from systolic_drift.intervention import InterventionMode, LinearIntervention
from systolic_drift.model_metrics import (
    DEFAULT_RATIO_THRESHOLDS,
    compare_logits,
    logprob_conformance,
    sequence_logprob_deltas,
    token_logprobs,
)
from systolic_drift.plans import decoder_units
from systolic_drift.runtime import (
    SUPPORTED_DEVICES,
    SUPPORTED_MODEL_DTYPES,
    resolve_projection,
)

SCHEMA_VERSION = "1.0"
DEFAULT_MAX_HOST_LOGIT_ELEMENTS = 64_000_000  # 256 MB of float32 reference logits


def named_configs() -> dict[str, NamedConfig]:
    """Every labelled configuration from the v0.2 to v0.5 configuration sets."""
    out: dict[str, NamedConfig] = {}
    for configs in CONFIG_SETS.values():
        for c in configs:
            out.setdefault(c.label, c)
    return out


@dataclass(frozen=True)
class ExecutionPath:
    """One way of computing next-token logits for a fixed token sequence."""

    label: str
    device: str = "cpu"
    dtype: str = "float32"
    prefill_chunk: int | None = None
    emulate: str | None = None

    @property
    def model_key(self) -> tuple[str, str]:
        return (self.device, self.dtype)

    @property
    def forward_mode(self) -> str:
        if self.prefill_chunk is None:
            return "full (one forward, no KV cache)"
        if self.prefill_chunk == 1:
            return "incremental decode (KV cache, 1 token per forward)"
        return f"chunked prefill (KV cache, {self.prefill_chunk} tokens per forward)"

    def validate(self) -> None:
        if not self.label or "," in self.label:
            raise ValueError(
                f"Path label must be non-empty without commas: {self.label!r}"
            )
        if self.device not in SUPPORTED_DEVICES:
            raise ValueError(
                f"Path '{self.label}': device '{self.device}' unsupported; "
                f"supported: {SUPPORTED_DEVICES}"
            )
        if self.dtype not in SUPPORTED_MODEL_DTYPES:
            raise ValueError(
                f"Path '{self.label}': dtype '{self.dtype}' unsupported; "
                f"supported: {tuple(SUPPORTED_MODEL_DTYPES)}"
            )
        if self.prefill_chunk is not None and (
            isinstance(self.prefill_chunk, bool)
            or not isinstance(self.prefill_chunk, int)
            or self.prefill_chunk < 1
        ):
            raise ValueError(
                f"Path '{self.label}': prefill_chunk must be None or an int >= 1, "
                f"got {self.prefill_chunk!r}"
            )
        if self.emulate is not None:
            if self.emulate not in named_configs():
                raise ValueError(
                    f"Path '{self.label}': unknown emulation config '{self.emulate}'; "
                    "list them with `systolic-drift configs`"
                )
            if self.prefill_chunk is not None:
                raise ValueError(
                    f"Path '{self.label}': emulation is supported with the full forward only "
                    "(each projection must run exactly once per forward pass)"
                )
            if self.dtype != "float32":
                raise ValueError(
                    f"Path '{self.label}': emulation is validated for float32 models only"
                )

    def describe(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "forward_mode": self.forward_mode,
            "emulation_scope": (
                "every decoder projection (q/k/v/o/gate/up/down), uniform"
                if self.emulate
                else None
            ),
        }


_PATH_KEYS = {"device", "dtype", "prefill", "emulate"}


def parse_path(text: str, label: str) -> ExecutionPath:
    """Parse ``key=value`` pairs, e.g. ``device=mps,dtype=bfloat16,prefill=1,emulate=LABEL``.

    ``prefill`` is ``full`` (default) or a positive chunk size. Missing keys take the defaults
    (``cpu``, ``float32``, ``full``, no emulation).
    """
    fields: dict[str, Any] = {}
    for part in (p.strip() for p in text.split(",")):
        if not part:
            continue
        if "=" not in part:
            raise ValueError(
                f"Path '{label}': expected key=value, got '{part}' (keys: {sorted(_PATH_KEYS)})"
            )
        key, value = (s.strip() for s in part.split("=", 1))
        if key not in _PATH_KEYS:
            raise ValueError(
                f"Path '{label}': unknown key '{key}' (keys: {sorted(_PATH_KEYS)})"
            )
        if key in fields:
            raise ValueError(f"Path '{label}': duplicate key '{key}'")
        fields[key] = value
    chunk: int | None = None
    prefill = fields.pop("prefill", "full")
    if prefill != "full":
        try:
            chunk = int(prefill)
        except ValueError as exc:
            raise ValueError(
                f"Path '{label}': prefill must be 'full' or a positive integer, got '{prefill}'"
            ) from exc
    path = ExecutionPath(
        label=label,
        device=fields.get("device", "cpu"),
        dtype=fields.get("dtype", "float32"),
        prefill_chunk=chunk,
        emulate=fields.get("emulate"),
    )
    path.validate()
    return path


def path_spec_string(path: ExecutionPath) -> str:
    """Inverse of :func:`parse_path` (used in manifests and reproduction commands)."""
    parts = [f"device={path.device}", f"dtype={path.dtype}"]
    parts.append(
        "prefill=full"
        if path.prefill_chunk is None
        else f"prefill={path.prefill_chunk}"
    )
    if path.emulate:
        parts.append(f"emulate={path.emulate}")
    return ",".join(parts)


@dataclass(frozen=True)
class ConformanceSpec:
    reference: ExecutionPath
    candidates: tuple[ExecutionPath, ...]
    top_k: int = 5
    ratio_thresholds: tuple[float, ...] = DEFAULT_RATIO_THRESHOLDS
    repeat_check: bool = True
    max_host_logit_elements: int = DEFAULT_MAX_HOST_LOGIT_ELEMENTS

    def validate(self) -> None:
        if not self.candidates:
            raise ValueError("At least one candidate path is required")
        paths = (self.reference, *self.candidates)
        for p in paths:
            p.validate()
        labels = [p.label for p in paths]
        if len(set(labels)) != len(labels):
            raise ValueError(f"Duplicate path labels: {labels}")
        if self.top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {self.top_k}")
        if not self.ratio_thresholds or any(e <= 0 for e in self.ratio_thresholds):
            raise ValueError("ratio_thresholds must be a non-empty tuple of values > 0")
        if self.max_host_logit_elements < 1:
            raise ValueError("max_host_logit_elements must be >= 1")


# --------------------------------------------------------------------------------------------
# Execution
# --------------------------------------------------------------------------------------------


def _forward_full(model: nn.Module, ids: Sequence[int]) -> np.ndarray:
    device = next(model.parameters()).device
    x = torch.tensor([list(ids)], dtype=torch.long, device=device)
    with torch.inference_mode():
        out = model(input_ids=x, use_cache=False)
        return out.logits[0].detach().to("cpu", torch.float32).numpy().copy()


def _emulation_hooks(model: nn.Module, named: NamedConfig) -> list[LinearIntervention]:
    hooks = []
    for u in decoder_units(model):
        target = resolve_projection(model, u.layer_idx, u.projection)
        hooks.append(
            LinearIntervention(
                target.module,
                InterventionMode.INTERVENTION,
                named.config,
                target.module_name,
            )
        )
    return hooks


def run_path(
    model: nn.Module, path: ExecutionPath, sequences: Sequence[Sequence[int]]
) -> tuple[list[np.ndarray], float]:
    """Logits ``(T_i, V)`` for every sequence on ``path`` plus the total measured wall time."""
    if model.training:
        raise RuntimeError("Model must be in eval mode (call model.eval())")
    hooks = (
        _emulation_hooks(model, named_configs()[path.emulate]) if path.emulate else []
    )
    logits: list[np.ndarray] = []
    t0 = time.perf_counter()
    for seq in sequences:
        if path.prefill_chunk is not None:
            logits.append(run_chunked_prefill(model, seq, path.prefill_chunk).logits[0])
            continue
        with ExitStack() as stack:
            for iv in hooks:
                stack.enter_context(iv.attached())
            logits.append(_forward_full(model, seq))
        for iv in hooks:
            if len(iv.records) != 1 or iv.records[0].activation.shape[0] != len(seq):
                raise RuntimeError(
                    f"'{iv.module_name}' ran {len(iv.records)} times for one forward pass; "
                    "uniform emulation needs each projection to run exactly once"
                )
            iv.clear()
    wall = time.perf_counter() - t0
    return logits, wall


def greedy_continuations(
    model: nn.Module, sequences: Sequence[Sequence[int]], num_tokens: int
) -> list[tuple[int, ...]]:
    """Append ``num_tokens`` greedy tokens to each sequence (full forward per step, no cache).

    Ties resolve to the lowest token id. Generation does not stop at EOS, so every sequence
    gains exactly ``num_tokens`` tokens.
    """
    if num_tokens < 0:
        raise ValueError(f"num_tokens must be >= 0, got {num_tokens}")
    out = []
    for seq in sequences:
        ids = list(seq)
        for _ in range(num_tokens):
            ids.append(int(np.argmax(_forward_full(model, ids)[-1])))
        out.append(tuple(ids))
    return out


def _bitwise_equal(a: list[np.ndarray], b: list[np.ndarray]) -> tuple[bool, float]:
    same = all(
        x.shape == y.shape and np.array_equal(x, y) for x, y in zip(a, b, strict=True)
    )
    diff = max(
        float(np.max(np.abs(x.astype(np.float64) - y.astype(np.float64))))
        for x, y in zip(a, b, strict=True)
    )
    return bool(same), diff


def compare_path_logits(
    ref_logits: list[np.ndarray],
    cand_logits: list[np.ndarray],
    sequences: Sequence[Sequence[int]],
    sequence_ids: Sequence[str],
    top_k: int,
    ratio_thresholds: tuple[float, ...],
) -> dict[str, Any]:
    """Token, sequence and distribution metrics of one candidate against the reference."""
    token_rows: list[dict[str, Any]] = []
    seq_rows: list[dict[str, Any]] = []
    ref_lp: list[np.ndarray] = []
    cand_lp: list[np.ndarray] = []
    for sid, seq, r, c in zip(
        sequence_ids, sequences, ref_logits, cand_logits, strict=True
    ):
        if r.shape != c.shape:
            raise ValueError(f"Sequence '{sid}': logits shapes {r.shape} vs {c.shape}")
        ids = np.asarray(seq, dtype=np.int64)
        lr = token_logprobs(r, ids)
        lc = token_logprobs(c, ids)
        ref_lp.append(lr)
        cand_lp.append(lc)
        cmp = compare_logits(r[:-1], c[:-1], k=top_k)
        for t in range(lr.shape[0]):
            delta = float(lr[t] - lc[t])
            token_rows.append(
                {
                    "sequence_id": sid,
                    "position": t,
                    "target_token_id": int(ids[t + 1]),
                    "logp_ref": float(lr[t]),
                    "logp_cand": float(lc[t]),
                    "delta_logp": delta,
                    "ratio": float(np.exp(-delta)),
                    "kl": float(cmp.kl[t]),
                    "greedy_flip": bool(cmp.flips[t]),
                    "ref_top1_margin": float(cmp.ref_margin[t]),
                    "target_is_ref_argmax": bool(cmp.ref_argmax[t] == ids[t + 1]),
                }
            )
        seq_delta = float(np.sum(lr - lc))
        seq_rows.append(
            {
                "sequence_id": sid,
                "num_scored_tokens": int(lr.shape[0]),
                "sum_logp_ref": float(np.sum(lr)),
                "sum_logp_cand": float(np.sum(lc)),
                "sequence_delta_logp": seq_delta,
                "sequence_ratio": float(np.exp(-seq_delta)),
                "max_abs_token_delta": float(np.max(np.abs(lr - lc))),
                "logits_bitwise_equal": bool(np.array_equal(r, c)),
            }
        )
    seq_deltas = sequence_logprob_deltas(ref_lp, cand_lp)
    dist = compare_logits(
        np.concatenate([r[:-1] for r in ref_logits]),
        np.concatenate([c[:-1] for c in cand_logits]),
        k=top_k,
    ).summary()
    summary = {
        "token": logprob_conformance(
            np.concatenate(ref_lp), np.concatenate(cand_lp), ratio_thresholds
        ),
        "sequence": {
            "num_sequences": len(seq_rows),
            "delta_mean_abs": float(np.mean(np.abs(seq_deltas))),
            "delta_max_abs": float(np.max(np.abs(seq_deltas))),
            "ratio_min": float(np.exp(-np.max(seq_deltas))),
            "ratio_max": float(np.exp(-np.min(seq_deltas))),
            "num_bitwise_equal": int(sum(r["logits_bitwise_equal"] for r in seq_rows)),
        },
        "distribution": dist,
    }
    return {"summary": summary, "tokens": token_rows, "sequences": seq_rows}


ModelLoader = Callable[[str, str], nn.Module]


class _ModelSlot:
    """Holds at most one model; loading another ``(device, dtype)`` releases the first."""

    def __init__(self, loader: ModelLoader) -> None:
        self._loader = loader
        self._key: tuple[str, str] | None = None
        self._model: nn.Module | None = None
        self.loads: list[tuple[str, str]] = []

    def get(self, key: tuple[str, str]) -> nn.Module:
        if key != self._key:
            self.release()
            self._model = self._loader(*key)
            self._key = key
            self.loads.append(key)
        assert self._model is not None
        return self._model

    def release(self) -> None:
        if self._model is None:
            return
        device = self._key[0] if self._key else "cpu"
        self._model = None
        self._key = None
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()


def run_conformance(
    load_model: ModelLoader,
    prompts: list[TokenizedPrompt],
    spec: ConformanceSpec,
    generate_tokens: int = 0,
) -> dict[str, Any]:
    """Score identical sequences on the reference and every candidate path; JSON-ready output.

    ``load_model(device, dtype)`` must return a supported model in eval mode. With
    ``generate_tokens > 0`` each prompt is first extended greedily on the reference path's
    model (without emulation), and those exact token sequences are scored by every path.
    """
    spec.validate()
    if not prompts:
        raise ValueError("At least one prompt is required")
    if generate_tokens and spec.reference.emulate:
        raise UsageError(
            "Greedy continuation runs on the reference path's model without emulation; use a "
            "non-emulated reference path or generate_tokens=0"
        )
    slot = _ModelSlot(load_model)
    ref_model = slot.get(spec.reference.model_key)
    base_seqs = [p.input_ids for p in prompts]
    t0 = time.perf_counter()
    sequences = greedy_continuations(ref_model, base_seqs, generate_tokens)
    generation_wall = time.perf_counter() - t0
    if any(len(s) < 2 for s in sequences):
        raise UsageError("Every sequence needs at least 2 tokens to score a next token")
    cfg = ref_model.config  # type: ignore[union-attr]
    architecture = {
        k: getattr(cfg, k, None)
        for k in (
            "model_type",
            "num_hidden_layers",
            "hidden_size",
            "intermediate_size",
            "vocab_size",
            "tie_word_embeddings",
            "_attn_implementation",
        )
    }
    vocab = int(ref_model.get_output_embeddings().weight.shape[0])
    host_elements = sum(len(s) for s in sequences) * vocab
    if host_elements > spec.max_host_logit_elements:
        raise UsageError(
            f"Reference logits need {host_elements} host elements (> limit "
            f"{spec.max_host_logit_elements}); use fewer or shorter sequences or raise the limit"
        )

    def execute(path: ExecutionPath) -> dict[str, Any]:
        model = slot.get(path.model_key)
        logits, wall = run_path(model, path, sequences)
        rec: dict[str, Any] = {"logits": logits, "wall_time_s": wall}
        if spec.repeat_check:
            again, wall2 = run_path(model, path, sequences)
            same, diff = _bitwise_equal(logits, again)
            rec["determinism"] = {
                "repeats": 2,
                "bitwise_identical": same,
                "logits_max_abs_diff": diff,
            }
            rec["repeat_wall_time_s"] = wall2
            del again
        else:
            rec["determinism"] = {"repeats": 1, "bitwise_identical": None}
        return rec

    ref = execute(spec.reference)
    # Group candidates by model so that each (device, dtype) is loaded once after the reference.
    order = sorted(
        range(len(spec.candidates)),
        key=lambda i: (
            spec.candidates[i].model_key != spec.reference.model_key,
            spec.candidates[i].model_key,
            i,
        ),
    )
    seq_ids = [p.prompt_id for p in prompts]
    comparisons: list[dict[str, Any] | None] = [None] * len(spec.candidates)
    paths_out: dict[str, Any] = {
        spec.reference.label: {
            **spec.reference.describe(),
            "role": "reference",
            "determinism": ref["determinism"],
            "measured_wall_time_s": ref["wall_time_s"],
        }
    }
    for i in order:
        cand_path = spec.candidates[i]
        cand = execute(cand_path)
        cmp = compare_path_logits(
            ref["logits"],
            cand["logits"],
            sequences,
            seq_ids,
            spec.top_k,
            spec.ratio_thresholds,
        )
        reasons = []
        if ref["determinism"]["bitwise_identical"] is False:
            reasons.append("reference path not run-to-run deterministic")
        if cand["determinism"]["bitwise_identical"] is False:
            reasons.append("candidate path not run-to-run deterministic")
        comparisons[i] = {
            "candidate": cand_path.label,
            "reference": spec.reference.label,
            "valid": not reasons,
            "invalid_reasons": reasons,
            **cmp,
        }
        paths_out[cand_path.label] = {
            **cand_path.describe(),
            "role": "candidate",
            "determinism": cand["determinism"],
            "measured_wall_time_s": cand["wall_time_s"],
        }
        del cand
    slot.release()
    return {
        "sequences": [
            {
                "sequence_id": sid,
                "prompt_tokens": len(base),
                "generated_tokens": len(seq) - len(base),
                "input_ids": list(seq),
            }
            for sid, base, seq in zip(seq_ids, base_seqs, sequences, strict=True)
        ],
        "generation": {
            "num_tokens": generate_tokens,
            "generator_path": spec.reference.label if generate_tokens else None,
            "rule": "greedy argmax, lowest id on ties, no EOS stop, full forward per step",
            "measured_wall_time_s": generation_wall,
        },
        "paths": paths_out,
        "comparisons": comparisons,
        "model_loads": [list(k) for k in slot.loads],
        "architecture": architecture,
    }
