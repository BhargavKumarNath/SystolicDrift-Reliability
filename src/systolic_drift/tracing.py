"""Read-only operation tracing of one request inside a Llama-family forward pass (v0.3 runtime).

Purpose: localise *where* a request's numerics first change when its execution context changes.
The tracer records, for one selected batch row and its real-token positions, the input and output
of every hooked module, then ``llama_op_graph`` describes the decoder's dataflow so that
``systolic_drift.invariance.attribute_ops`` can classify each operation.

Hooked modules (explicit paths, no fuzzy matching)::

    model.model.rotary_emb                      input: position_ids (kwarg), output: (cos, sin)
    model.model.layers[i].input_layernorm
    model.model.layers[i].self_attn.{q,k,v,o}_proj
    model.model.layers[i].post_attention_layernorm
    model.model.layers[i].mlp.{gate,up,down}_proj
    model.model.norm
    model.lm_head

Operations that are not modules are derived from neighbouring captures (pseudo-operations):

* ``attention_core``: RoPE application, optional KV-cache update, masked SDPA and head reshape.
  Inputs: q/k/v projection outputs and the rotary ``cos``/``sin``. Output: ``o_proj`` input.
* ``mlp_act``: ``silu(gate) * up``. Output: ``down_proj`` input.
* ``attn_residual`` / ``mlp_residual``: the two residual additions per decoder layer.
* ``embedding``: token lookup; its inputs (token ids) are identical by construction.

Hooks return ``None`` and never modify a tensor. ``trace_*`` callers must still verify that the
traced logits equal the untraced logits (the experiment does this by hash).

Inference only. Batch rows other than the selected one are never copied to host.
"""

from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn

from systolic_drift.runtime import num_decoder_layers

_LAYER_MODULES: tuple[tuple[str, str], ...] = (
    ("input_layernorm", "input_layernorm"),
    ("q_proj", "self_attn.q_proj"),
    ("k_proj", "self_attn.k_proj"),
    ("v_proj", "self_attn.v_proj"),
    ("o_proj", "self_attn.o_proj"),
    ("post_attention_layernorm", "post_attention_layernorm"),
    ("gate_proj", "mlp.gate_proj"),
    ("up_proj", "mlp.up_proj"),
    ("down_proj", "mlp.down_proj"),
)


@dataclass(frozen=True)
class Op:
    """One operation in the traced dataflow graph."""

    name: str
    kind: str  # module short name or pseudo-operation name
    layer: int | None
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]


@dataclass(frozen=True)
class RowSelection:
    """Which part of each hooked tensor to record: batch ``row``, sequence ``[start, stop)``.

    ``start=stop=None`` keeps every position of the call (used for chunked prefill, where each
    call carries only the new chunk of a single request).
    """

    row: int
    start: int | None = None
    stop: int | None = None


def _get(module: Any, dotted: str) -> nn.Module:
    for part in dotted.split("."):
        module = getattr(module, part)
    return module


class LlamaOpTracer:
    """Context-managed forward hooks that copy one request's rows of every hooked tensor."""

    def __init__(self, model: nn.Module, selection: RowSelection) -> None:
        self.num_layers = num_decoder_layers(model)  # validates the architecture
        self.selection = selection
        inner: Any = model.model
        self._targets: list[tuple[str, nn.Module]] = [("rotary", inner.rotary_emb)]
        for i in range(self.num_layers):
            layer = inner.layers[i]
            for short, path in _LAYER_MODULES:
                self._targets.append((f"L{i}.{short}", _get(layer, path)))
        lm_head: Any = model.lm_head
        self._targets += [("norm", inner.norm), ("lm_head", lm_head)]
        self._calls: dict[str, list[np.ndarray]] = {}
        self._handles: list[Any] = []

    def _select(self, t: torch.Tensor) -> np.ndarray:
        if t.ndim < 2:
            raise ValueError(
                f"Expected a (batch, seq, ...) tensor, got {tuple(t.shape)}"
            )
        s = self.selection
        rows = t[s.row, s.start : s.stop]
        host = torch.float64 if t.dtype == torch.float64 else torch.float32
        if not t.is_floating_point():
            host = torch.int64
        return rows.detach().to("cpu", host).numpy().copy()

    def _record(self, key: str, t: torch.Tensor) -> None:
        self._calls.setdefault(key, []).append(self._select(t))

    def _module_hook(self, name: str) -> Callable[..., None]:
        def hook(_m: nn.Module, args: tuple[Any, ...], output: Any) -> None:
            if len(args) != 1 or not isinstance(args[0], torch.Tensor):
                raise TypeError(f"'{name}' expected one positional tensor input")
            if not isinstance(output, torch.Tensor):
                raise TypeError(
                    f"'{name}' returned {type(output).__name__}, expected Tensor"
                )
            self._record(f"{name}.in", args[0])
            self._record(f"{name}.out", output)

        return hook

    def _rotary_hook(
        self, _m: nn.Module, _args: tuple[Any, ...], kwargs: dict[str, Any], output: Any
    ) -> None:
        pos = kwargs.get("position_ids")
        if not isinstance(pos, torch.Tensor):
            raise TypeError("rotary_emb was called without a position_ids tensor kwarg")
        if not (isinstance(output, tuple) and len(output) == 2):
            raise TypeError("rotary_emb must return (cos, sin)")
        self._record("rotary.pos", pos)
        self._record("rotary.cos", output[0])
        self._record("rotary.sin", output[1])

    @contextmanager
    def attached(self) -> Generator["LlamaOpTracer"]:
        if self._handles:
            raise RuntimeError("Tracer is already attached")
        self._calls = {}
        try:
            for name, module in self._targets:
                if name == "rotary":
                    h = module.register_forward_hook(
                        self._rotary_hook, with_kwargs=True
                    )
                else:
                    h = module.register_forward_hook(self._module_hook(name))
                self._handles.append(h)
            yield self
        finally:
            for h in self._handles:
                h.remove()
            self._handles = []

    def tensors(self, expected_calls: int) -> dict[str, np.ndarray]:
        """Captured tensors, concatenated over calls along the position axis."""
        if not self._calls:
            raise RuntimeError(
                "Nothing was captured; run a forward pass inside attached()"
            )
        out = {}
        for key, parts in self._calls.items():
            if len(parts) != expected_calls:
                raise RuntimeError(
                    f"'{key}' was captured {len(parts)} times, expected {expected_calls}"
                )
            out[key] = np.concatenate(parts, axis=0)
        return out


def llama_op_graph(num_layers: int) -> list[Op]:
    """Execution-ordered dataflow of a Llama decoder in terms of ``LlamaOpTracer`` keys."""
    if num_layers < 1:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}")

    def mod(layer: int, short: str) -> Op:
        p = f"L{layer}.{short}"
        return Op(p, short, layer, (f"{p}.in",), (f"{p}.out",))

    ops = [
        Op("rotary_embedding", "rotary_embedding", None, ("rotary.pos",),
           ("rotary.cos", "rotary.sin")),
        Op("embedding", "embedding", None, (), ("L0.input_layernorm.in",)),
    ]  # fmt: skip
    for i in range(num_layers):
        p = f"L{i}"
        nxt = f"L{i + 1}.input_layernorm.in" if i + 1 < num_layers else "norm.in"
        ops += [
            mod(i, "input_layernorm"),
            mod(i, "q_proj"),
            mod(i, "k_proj"),
            mod(i, "v_proj"),
            Op(f"{p}.attention_core", "attention_core", i,
               (f"{p}.q_proj.out", f"{p}.k_proj.out", f"{p}.v_proj.out",
                "rotary.cos", "rotary.sin"),
               (f"{p}.o_proj.in",)),
            mod(i, "o_proj"),
            Op(f"{p}.attn_residual", "attn_residual", i,
               (f"{p}.input_layernorm.in", f"{p}.o_proj.out"),
               (f"{p}.post_attention_layernorm.in",)),
            mod(i, "post_attention_layernorm"),
            mod(i, "gate_proj"),
            mod(i, "up_proj"),
            Op(f"{p}.mlp_act", "mlp_act", i, (f"{p}.gate_proj.out", f"{p}.up_proj.out"),
               (f"{p}.down_proj.in",)),
            mod(i, "down_proj"),
            Op(f"{p}.mlp_residual", "mlp_residual", i,
               (f"{p}.post_attention_layernorm.in", f"{p}.down_proj.out"), (nxt,)),
        ]  # fmt: skip
    ops += [
        Op("final_norm", "final_norm", None, ("norm.in",), ("norm.out",)),
        Op("lm_head", "lm_head", None, ("lm_head.in",), ("lm_head.out",)),
    ]
    return ops
