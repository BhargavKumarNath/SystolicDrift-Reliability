"""Batch-invariance and execution-path experiment (v0.3).

Question: does a fixed request (identical weights, identical token ids, teacher-forced) receive
bitwise-identical logits when only its execution context changes? Each candidate context changes
one declared dimension relative to a baseline:

==================  =====================================================  =====================
dimension           what changes (everything else fixed)                   baseline
==================  =====================================================  =====================
``batch_size``      batch size B; equal-length requests, no padding/mask   request alone (B=1)
``order``           slot of each request; same members, same B             same batch, orig order
``padding``         explicit all-ones mask, or padding by ``e`` tokens on  request alone
                    the left or right (batch size 1)
``composition``     neighbouring requests; same B, slot 0, fixed padded    first neighbour set
                    length and padding side
``prefill_chunk``   KV-cache prefill in chunks of ``c`` tokens, or one     request alone
                    cached call (``cache_full``); batch size 1
==================  =====================================================  =====================

Every context is executed ``repeats`` times back to back (run-to-run determinism), every
reference is re-executed at the end (reference revisit), and every non-bitwise-equal comparison
can be attributed to the first operation whose inputs are bitwise equal but whose outputs differ
(``systolic_drift.tracing`` + ``systolic_drift.invariance``). Traced executions must reproduce the
untraced logits bitwise (trace control) before their attribution is reported.

The model must be a supported Llama-family causal LM in eval mode. Inference only.
"""

import statistics
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import torch
from torch import nn

from systolic_drift.batching import (
    PADDING_SIDES,
    BatchOutput,
    pack_batch,
    row_invariance_probe,
    run_chunked_prefill,
    run_packed,
)
from systolic_drift.errors import UsageError
from systolic_drift.experiment import (
    TokenizedPrompt,
    environment_metadata,
    git_state,
    model_metadata,
    package_version,
    prompt_records,
)
from systolic_drift.invariance import (
    array_digest,
    attribute_ops,
    compare_request,
    max_abs_diff,
    run_to_run_check,
    summarize_attribution,
)
from systolic_drift.runtime import num_decoder_layers
from systolic_drift.tracing import LlamaOpTracer, RowSelection, llama_op_graph

SCHEMA_VERSION = "0.3"
_PROBE_KINDS = (
    "input_layernorm", "q_proj", "k_proj", "v_proj", "o_proj", "post_attention_layernorm",
    "gate_proj", "up_proj", "down_proj",
)  # fmt: skip
DIMENSIONS = ("batch_size", "order", "padding", "composition", "prefill_chunk")


@dataclass(frozen=True)
class Request:
    """A fixed token sequence evaluated teacher-forced at every position."""

    request_id: str
    prompt_id: str
    input_ids: tuple[int, ...]

    @property
    def num_tokens(self) -> int:
        return len(self.input_ids)


@dataclass(frozen=True)
class ExecutionContext:
    """One way of executing a set of requests. ``members`` lists request ids in slot order."""

    context_id: str
    dimension: str  # "reference" or one of DIMENSIONS
    varied: str  # the value of the varied dimension, e.g. "batch_size=4"
    members: tuple[str, ...]
    padding_side: str = "right"
    pad_to: int | None = None
    explicit_mask: bool = False
    prefill_chunk: int | None = None  # None: one forward pass without KV cache
    compare_slots: tuple[int, ...] | None = None  # None: compare every member
    matched_baseline: str | None = None  # context id, besides each request's reference

    @property
    def batch_size(self) -> int:
        return len(self.members)


@dataclass(frozen=True)
class BatchInvarianceSpec:
    """Which contexts to build. Resource limits are enforced in ``validate``."""

    batch_sizes: tuple[int, ...] = (2, 4, 8)
    order_batch_size: int = 4
    pad_extra: tuple[int, ...] = (1, 16)
    padding_sides: tuple[str, ...] = ("right", "left")
    composition_batch_size: int = 4
    composition_sets: int = 3
    composition_padding_side: str = "right"
    prefill_chunks: tuple[int, ...] = (1, 4, 16)
    include_cache_full: bool = True
    equal_len: int | None = None  # None: shortest prompt length
    repeats: int = 3
    top_k: int = 5
    attribute: bool = True
    max_attributions: int = 400
    kernel_probe: bool = True
    probe_modules: tuple[str, ...] = (
        "L0.input_layernorm", "L0.q_proj", "L0.k_proj", "L0.down_proj", "lm_head",
    )  # fmt: skip
    probe_row_counts: tuple[int, ...] = (1, 2, 3, 4, 8, 16, 32, 64, 128)
    max_contexts: int = 256
    max_batch_tokens: int = 1024  # batch_size * padded_len per forward
    pad_token_id: int | None = None  # None: tokenizer pad, else eos, else 0
    notes: dict[str, Any] = field(default_factory=dict)

    def validate(self, num_prompts: int | None = None) -> None:
        def positive(name: str, values: tuple[int, ...], minimum: int = 1) -> None:
            if any(
                isinstance(v, bool) or not isinstance(v, int) or v < minimum
                for v in values
            ):
                raise ValueError(f"{name} must contain ints >= {minimum}, got {values}")
            if len(set(values)) != len(values):
                raise ValueError(f"{name} contains duplicates: {values}")

        positive("batch_sizes", self.batch_sizes, 2)
        positive("pad_extra", self.pad_extra)
        positive("prefill_chunks", self.prefill_chunks)
        positive("order_batch_size", (self.order_batch_size,), 2)
        positive("composition_batch_size", (self.composition_batch_size,), 2)
        positive("composition_sets", (self.composition_sets,), 2)
        positive("repeats", (self.repeats,), 2)
        positive("top_k", (self.top_k,))
        positive("probe_row_counts", self.probe_row_counts)
        for name in self.probe_modules:
            if name != "lm_head" and (
                not name.startswith("L") or name.split(".", 1)[-1] not in _PROBE_KINDS
            ):
                raise ValueError(
                    f"probe module '{name}' must be 'lm_head' or 'L<i>.<kind>' with kind in "
                    f"{_PROBE_KINDS}"
                )
        for side in (*self.padding_sides, self.composition_padding_side):
            if side not in PADDING_SIDES:
                raise ValueError(
                    f"padding side must be one of {PADDING_SIDES}, got '{side}'"
                )
        if self.equal_len is not None:
            positive("equal_len", (self.equal_len,))
        if num_prompts is not None:
            needed = max(
                *self.batch_sizes, self.order_batch_size, self.composition_batch_size
            )
            if num_prompts < needed:
                raise UsageError(
                    f"{num_prompts} prompts cannot fill a batch of {needed} distinct requests"
                )


# --------------------------------------------------------------------------------------------
# Context construction
# --------------------------------------------------------------------------------------------


def build_requests(
    prompts: list[TokenizedPrompt], equal_len: int | None
) -> tuple[list[Request], list[Request], int]:
    """Natural-length requests and requests truncated to a common length ``T_eq``."""
    if not prompts:
        raise ValueError("At least one prompt is required")
    shortest = min(len(p.input_ids) for p in prompts)
    t_eq = shortest if equal_len is None else equal_len
    if t_eq > shortest:
        raise ValueError(
            f"equal_len={t_eq} exceeds the shortest prompt ({shortest} tokens)"
        )
    natural = [Request(p.prompt_id, p.prompt_id, p.input_ids) for p in prompts]
    equal = [
        Request(f"{p.prompt_id}[:{t_eq}]", p.prompt_id, p.input_ids[:t_eq])
        for p in prompts
    ]
    return natural, equal, t_eq


def build_contexts(
    natural: list[Request], equal: list[Request], spec: BatchInvarianceSpec
) -> list[ExecutionContext]:
    """Deterministic context list; baselines always precede the contexts that use them."""
    spec.validate(len(natural))
    ctx: list[ExecutionContext] = [
        ExecutionContext(
            f"ref:{r.request_id}", "reference", "batch_size=1", (r.request_id,)
        )
        for r in (*natural, *equal)
    ]
    eq_ids = [r.request_id for r in equal]
    for b in spec.batch_sizes:
        ctx.append(
            ExecutionContext(
                f"bs{b}", "batch_size", f"batch_size={b}", tuple(eq_ids[:b])
            )
        )

    ob = spec.order_batch_size
    base_id = f"bs{ob}"
    if ob not in spec.batch_sizes:
        ctx.append(
            ExecutionContext(
                base_id, "batch_size", f"batch_size={ob}", tuple(eq_ids[:ob])
            )
        )
    ctx.append(
        ExecutionContext(
            f"order_rev{ob}", "order", f"reversed_order_b{ob}",
            tuple(reversed(eq_ids[:ob])), matched_baseline=base_id,
        )
    )  # fmt: skip

    for r in natural:
        rid = r.request_id
        ctx.append(
            ExecutionContext(f"mask:{rid}", "padding", "explicit_all_ones_mask", (rid,),
                             explicit_mask=True)
        )  # fmt: skip
        for side in spec.padding_sides:
            for e in spec.pad_extra:
                ctx.append(
                    ExecutionContext(f"pad_{side}+{e}:{rid}", "padding", f"{side}_pad+{e}",
                                     (rid,), padding_side=side, pad_to=r.num_tokens + e)
                )  # fmt: skip

    cb = spec.composition_batch_size
    pad_to = max(r.num_tokens for r in natural)
    ids = [r.request_id for r in natural]
    for i, rid in enumerate(ids):
        others = ids[i + 1 :] + ids[:i]
        first = None
        for j in range(spec.composition_sets):
            neigh = [others[(j * (cb - 1) + k) % len(others)] for k in range(cb - 1)]
            cid = f"comp{cb}:{rid}:set{j}"
            ctx.append(
                ExecutionContext(
                    cid, "composition", f"neighbours_set{j}", (rid, *neigh),
                    padding_side=spec.composition_padding_side, pad_to=pad_to,
                    compare_slots=(0,), matched_baseline=first,
                )
            )  # fmt: skip
            first = first or cid

    for r in natural:
        chunks = sorted({c for c in spec.prefill_chunks if c < r.num_tokens})
        for c in chunks:
            ctx.append(
                ExecutionContext(f"chunk{c}:{r.request_id}", "prefill_chunk", f"chunk={c}",
                                 (r.request_id,), prefill_chunk=c)
            )  # fmt: skip
        if spec.include_cache_full:
            ctx.append(
                ExecutionContext(f"cache_full:{r.request_id}", "prefill_chunk", "cache_full",
                                 (r.request_id,), prefill_chunk=r.num_tokens)
            )  # fmt: skip

    if len(ctx) > spec.max_contexts:
        raise UsageError(
            f"{len(ctx)} contexts exceed max_contexts={spec.max_contexts}; narrow the spec"
        )
    by_id = {c.context_id for c in ctx}
    if len(by_id) != len(ctx):
        raise ValueError("Duplicate context ids")
    return ctx


# --------------------------------------------------------------------------------------------
# Execution
# --------------------------------------------------------------------------------------------


def _context_layout(
    ctx: ExecutionContext, requests: dict[str, Request], pad_token_id: int
) -> dict[str, Any]:
    seqs = [requests[m].input_ids for m in ctx.members]
    if ctx.prefill_chunk is not None:
        if ctx.batch_size != 1:
            raise ValueError("Chunked prefill is implemented for batch size 1 only")
        n = len(seqs[0])
        return {
            "mode": "chunked_prefill",
            "packed": None,
            "padded_len": n,
            "attention_mask_passed": False,
            "use_cache": True,
            "num_forward_calls": -(-n // ctx.prefill_chunk),
        }
    packed = pack_batch(
        seqs,
        padding_side=ctx.padding_side,
        pad_to=ctx.pad_to,
        pad_token_id=pad_token_id,
        explicit_mask=ctx.explicit_mask,
    )
    return {
        "mode": "packed",
        "packed": packed,
        "padded_len": packed.padded_len,
        "attention_mask_passed": packed.attention_mask is not None,
        "use_cache": False,
        "num_forward_calls": 1,
    }


def execute_context(
    model: nn.Module,
    ctx: ExecutionContext,
    requests: dict[str, Request],
    pad_token_id: int,
) -> BatchOutput:
    layout = _context_layout(ctx, requests, pad_token_id)
    if layout["mode"] == "chunked_prefill":
        assert ctx.prefill_chunk is not None
        return run_chunked_prefill(
            model, requests[ctx.members[0]].input_ids, ctx.prefill_chunk
        )
    return run_packed(model, layout["packed"])


def trace_request(
    model: nn.Module,
    ctx: ExecutionContext,
    requests: dict[str, Request],
    slot: int,
    pad_token_id: int,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Traced execution of ``ctx``; returns the slot's trace and its logits."""
    layout = _context_layout(ctx, requests, pad_token_id)
    if layout["mode"] == "packed":
        start, stop = layout["packed"].spans[slot]
        selection = RowSelection(slot, start, stop)
    else:
        selection = RowSelection(0)
    tracer = LlamaOpTracer(model, selection)
    with tracer.attached():
        out = execute_context(model, ctx, requests, pad_token_id)
    return tracer.tensors(layout["num_forward_calls"]), out.logits[slot]


def _slots(ctx: ExecutionContext) -> tuple[int, ...]:
    return (
        ctx.compare_slots
        if ctx.compare_slots is not None
        else tuple(range(ctx.batch_size))
    )


def _residual_profile(
    ref: dict[str, np.ndarray], test: dict[str, np.ndarray], num_layers: int
) -> list[float]:
    keys = [f"L{i}.input_layernorm.in" for i in range(num_layers)] + ["norm.in"]
    return [max_abs_diff(ref[k], test[k]) for k in keys]


def _strip_per_position(cmp: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in cmp.items() if k != "per_position"}


def _per_position_json(cmp: dict[str, Any]) -> dict[str, list[Any]]:
    pp = cmp["per_position"]
    return {k: np.asarray(v).tolist() for k, v in pp.items()}


def run_batch_invariance(
    model: nn.Module,
    prompts: list[TokenizedPrompt],
    spec: BatchInvarianceSpec,
    pad_token_id: int,
) -> dict[str, Any]:
    """Execute every context, check determinism, compare requests and attribute differences."""
    num_layers = num_decoder_layers(model)
    natural, equal, t_eq = build_requests(prompts, spec.equal_len)
    requests = {r.request_id: r for r in (*natural, *equal)}
    contexts = build_contexts(natural, equal, spec)
    ctx_by_id = {c.context_id: c for c in contexts}
    for c in contexts:
        layout = _context_layout(c, requests, pad_token_id)
        if c.batch_size * layout["padded_len"] > spec.max_batch_tokens:
            raise ValueError(
                f"Context {c.context_id}: {c.batch_size} x {layout['padded_len']} tokens exceed "
                f"max_batch_tokens={spec.max_batch_tokens}"
            )
    needed_baselines = {c.matched_baseline for c in contexts if c.matched_baseline}

    reference_logits: dict[str, np.ndarray] = {}
    kept_logits: dict[str, dict[str, np.ndarray]] = {}  # matched baselines only
    digests: dict[tuple[str, str], str] = {}
    deterministic: dict[str, bool] = {}
    floors: dict[str, float] = {}
    context_rows: list[dict[str, Any]] = []
    comparisons: list[dict[str, Any]] = []
    per_position: list[dict[str, Any]] = []

    def compare(
        kind: str, base_id: str, base: np.ndarray, ctx: ExecutionContext, rid: str,
        slot: int, test: np.ndarray, r2r_floor: float,
    ) -> None:  # fmt: skip
        cmp = compare_request(base, test, spec.top_k)
        cid = f"{ctx.context_id}|{rid}|vs:{base_id}"
        req = requests[rid]
        interpretable = deterministic[ctx.context_id] and deterministic[base_id]
        comparisons.append(
            {
                "comparison_id": cid,
                "comparison": kind,
                "dimension": ctx.dimension,
                "varied": ctx.varied,
                "request_id": rid,
                "prompt_id": req.prompt_id,
                "num_tokens": req.num_tokens,
                "baseline_context": base_id,
                "candidate_context": ctx.context_id,
                "candidate_slot": slot,
                "candidate_batch_size": ctx.batch_size,
                "interpretable": interpretable,
                "run_to_run_floor_max_abs": r2r_floor,
                **_strip_per_position(cmp),
            }
        )
        if not cmp["bitwise_equal"]:
            per_position.append({"comparison_id": cid, **_per_position_json(cmp)})

    for ctx in contexts:
        layout = _context_layout(ctx, requests, pad_token_id)
        runs = [
            execute_context(model, ctx, requests, pad_token_id)
            for _ in range(spec.repeats)
        ]
        checks = [
            run_to_run_check([run.logits[s] for run in runs])
            for s in range(ctx.batch_size)
        ]
        det = all(ch["bitwise_deterministic"] for ch in checks)
        floor = max(ch["max_abs_diff"] for ch in checks)
        deterministic[ctx.context_id] = det
        floors[ctx.context_id] = floor
        first = runs[0].logits
        for s, m in enumerate(ctx.members):
            digests[(ctx.context_id, m)] = array_digest(first[s])
        walls = [run.wall_time_s for run in runs]
        real = sum(requests[m].num_tokens for m in ctx.members)
        context_rows.append(
            {
                "context_id": ctx.context_id,
                "dimension": ctx.dimension,
                "varied": ctx.varied,
                "members": list(ctx.members),
                "batch_size": ctx.batch_size,
                "padded_len": layout["padded_len"],
                "padding_side": ctx.padding_side
                if layout["mode"] == "packed"
                else None,
                "attention_mask_passed": layout["attention_mask_passed"],
                "prefill_chunk": ctx.prefill_chunk,
                "use_cache": layout["use_cache"],
                "num_forward_calls": layout["num_forward_calls"],
                "real_tokens": real,
                "padded_tokens": ctx.batch_size * layout["padded_len"] - real,
                "repeats": spec.repeats,
                "run_to_run_bitwise": det,
                "run_to_run_max_abs_diff": floor,
                "measured_wall_s_median": statistics.median(walls),
                "measured_wall_s_min": min(walls),
                "measured_wall_s_all": walls,
                "logits_sha256": {m: digests[(ctx.context_id, m)] for m in ctx.members},
            }
        )

        if ctx.dimension == "reference":
            reference_logits[ctx.members[0]] = first[0]
            continue
        if ctx.context_id in needed_baselines:
            # Dependents compare the same requests this baseline compares (all slots of the
            # batch-size baseline, slot 0 of a composition baseline), so keep only those.
            kept_logits[ctx.context_id] = {
                ctx.members[s]: first[s] for s in _slots(ctx)
            }
        for s in _slots(ctx):
            rid = ctx.members[s]
            ref_ctx = f"ref:{rid}"
            r2r = max(floor, floors[ref_ctx])
            compare(
                "vs_reference",
                ref_ctx,
                reference_logits[rid],
                ctx,
                rid,
                s,
                first[s],
                r2r,
            )
            if ctx.matched_baseline:
                mb = ctx.matched_baseline
                r2r = max(floor, floors[mb])
                compare(
                    "vs_matched", mb, kept_logits[mb][rid], ctx, rid, s, first[s], r2r
                )
        del runs, first

    revisit = []
    for rid, ref in reference_logits.items():
        again = execute_context(model, ctx_by_id[f"ref:{rid}"], requests, pad_token_id)
        revisit.append(
            {
                "request_id": rid,
                "bitwise_equal": array_digest(again.logits[0]) == array_digest(ref),
                "max_abs_diff": max_abs_diff(ref, again.logits[0]),
            }
        )
    kept_logits.clear()

    attributions = _attribute(
        model, comparisons, ctx_by_id, requests, digests, spec, num_layers, pad_token_id
    )
    probe = (
        _kernel_probe(model, ctx_by_id[f"ref:{natural[0].request_id}"], requests, spec,
                      num_layers, pad_token_id)
        if spec.kernel_probe
        else []
    )  # fmt: skip
    return {
        "num_layers": num_layers,
        "equal_len": t_eq,
        "pad_token_id": pad_token_id,
        "requests": [asdict(r) for r in requests.values()],
        "contexts": [asdict(c) for c in contexts],
        "context_runs": context_rows,
        "comparisons": comparisons,
        "per_position": per_position,
        "reference_revisit": revisit,
        "attributions": attributions["records"],
        "attribution_status": attributions["status"],
        "kernel_probe": probe,
    }


def _probe_target(model: nn.Module, name: str, num_layers: int) -> nn.Module:
    if name == "lm_head":
        return model.lm_head  # type: ignore[return-value]
    layer_s, kind = name.split(".", 1)
    layer = int(layer_s[1:])
    if not 0 <= layer < num_layers:
        raise ValueError(
            f"probe module '{name}': layer out of range [0, {num_layers - 1}]"
        )
    path = {"q_proj": "self_attn.q_proj", "k_proj": "self_attn.k_proj",
            "v_proj": "self_attn.v_proj", "o_proj": "self_attn.o_proj",
            "gate_proj": "mlp.gate_proj", "up_proj": "mlp.up_proj",
            "down_proj": "mlp.down_proj"}.get(kind, kind)  # fmt: skip
    module: Any = model.model.layers[layer]  # type: ignore[union-attr]
    for part in path.split("."):
        module = getattr(module, part)
    return module


def _kernel_probe(
    model: nn.Module,
    ref_ctx: ExecutionContext,
    requests: dict[str, Request],
    spec: BatchInvarianceSpec,
    num_layers: int,
    pad_token_id: int,
) -> list[dict[str, Any]]:
    """Row-count invariance of selected row-wise modules on real activations of one request."""
    trace, _ = trace_request(model, ref_ctx, requests, 0, pad_token_id)
    out = []
    for name in spec.probe_modules:
        module = _probe_target(model, name, num_layers)
        rows = trace[f"{name}.in"]
        for r in row_invariance_probe(module, rows, spec.probe_row_counts):
            out.append(
                {
                    "module": name,
                    "module_type": type(module).__name__,
                    "request_id": ref_ctx.members[0],
                    "reference_rows": int(rows.shape[0]),
                    **r,
                }
            )
    del trace
    return out


def _attribute(
    model: nn.Module,
    comparisons: list[dict[str, Any]],
    ctx_by_id: dict[str, ExecutionContext],
    requests: dict[str, Request],
    digests: dict[tuple[str, str], str],
    spec: BatchInvarianceSpec,
    num_layers: int,
    pad_token_id: int,
) -> dict[str, Any]:
    pending = [c for c in comparisons if not c["bitwise_equal"]]
    status = {
        "enabled": spec.attribute,
        "eligible": len(pending),
        "attributed": 0,
        "skipped_over_limit": 0,
        "trace_control_failures": 0,
    }
    if not spec.attribute:
        status["skipped_over_limit"] = len(pending)
        return {"records": [], "status": status}
    if len(pending) > spec.max_attributions:
        status["skipped_over_limit"] = len(pending) - spec.max_attributions
        pending = pending[: spec.max_attributions]

    graph = llama_op_graph(num_layers)
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for c in pending:
        groups[(c["baseline_context"], c["request_id"])].append(c)

    records = []
    for (base_id, rid), group in groups.items():
        base_ctx = ctx_by_id[base_id]
        base_slot = base_ctx.members.index(rid)
        base_trace, base_logits = trace_request(
            model, base_ctx, requests, base_slot, pad_token_id
        )
        base_ok = array_digest(base_logits) == digests[(base_id, rid)]
        for c in group:
            ctx = ctx_by_id[c["candidate_context"]]
            trace, logits = trace_request(
                model, ctx, requests, c["candidate_slot"], pad_token_id
            )
            ok = base_ok and array_digest(logits) == digests[(ctx.context_id, rid)]
            ops = attribute_ops(graph, base_trace, trace)
            summary = summarize_attribution(ops)
            status["attributed"] += 1
            status["trace_control_failures"] += int(not ok)
            records.append(
                {
                    "comparison_id": c["comparison_id"],
                    "dimension": c["dimension"],
                    "varied": c["varied"],
                    "trace_control_passed": ok,
                    **summary,
                    "residual_max_abs_by_layer": _residual_profile(
                        base_trace, trace, num_layers
                    ),
                    "non_invariant_ops": [
                        asdict(o) for o in ops if o.classification != "invariant"
                    ][:64],
                }
            )
            del trace
        del base_trace
    return {"records": records, "status": status}


# --------------------------------------------------------------------------------------------
# Manifest
# --------------------------------------------------------------------------------------------


def blas_info() -> str | None:
    """``BLAS_INFO`` from ``torch.__config__.show()`` (e.g. ``accelerate`` on macOS wheels)."""
    for token in torch.__config__.show().replace(",", " ").split():
        if token.startswith("BLAS_INFO="):
            return token.split("=", 1)[1]
    return None


def build_batch_manifest(
    *,
    model: nn.Module,
    model_id: str,
    requested_revision: str | None,
    resolved_revision: str | None,
    model_dtype: str,
    device: str,
    prompts: list[TokenizedPrompt],
    max_seq_len: int,
    spec: BatchInvarianceSpec,
    pad_token_id: int,
    equal_len: int,
    seed: int,
    deterministic_algorithms: bool,
    tokenizer_info: dict[str, Any],
) -> dict[str, Any]:
    """Everything needed to reproduce the experiment. Raw prompt text only if it was retained."""
    return {
        "schema_version": SCHEMA_VERSION,
        "experiment": "batch_invariance",
        "systolic_drift_version": package_version(),
        "git": git_state(),
        "environment": {
            **environment_metadata(device, deterministic_algorithms),
            "torch_blas": blas_info(),
        },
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
            "batch_size": "varies per context (contexts.csv)",
            "padding": "per context; explicit position_ids; attention mask only when padded or "
            "requested (padding contract in systolic_drift.batching)",
            "use_cache": "False, except prefill_chunk contexts (DynamicCache)",
            "pad_token_id": pad_token_id,
            "equal_len": equal_len,
            "max_seq_len": max_seq_len,
            "prompt_text_stored": any(p.text is not None for p in prompts),
            "prompts": prompt_records(prompts),
        },
        "references": {
            "behavioural": (
                f"each request alone on {device} in {model_dtype}: batch size 1, no padding, no "
                "mask, one forward pass, no KV cache, same process. A reference for invariance, "
                "not a mathematically exact result"
            ),
            "matched": "order and composition contexts are also compared with a matched "
            "baseline that differs only in the varied dimension",
        },
        "spec": asdict(spec),
        "seed": seed,
    }
