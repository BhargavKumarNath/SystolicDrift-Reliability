"""Batched and chunked execution of teacher-forced requests (v0.3 runtime).

A *request* is a fixed token sequence. This module executes requests in different execution
contexts and returns each request's logits at its own token positions, so that the same request
can be compared across contexts position by position.

Padding contract (Llama family, verified in tests)
--------------------------------------------------
* Every request occupies one batch row. Its real tokens keep their order and are placed at
  ``[0, T)`` (right padding) or ``[L - T, L)`` (left padding) of a row of padded length ``L``.
* ``position_ids`` are always passed explicitly. Real tokens get ``0 .. T-1`` regardless of the
  padding side, so RoPE sees the same absolute positions as in an unpadded run. (transformers 5.x
  Llama derives default positions from ``arange(L)`` and ignores the attention mask; for left
  padding that shifts every position by ``L - T``.) Pad positions get ``T .. L-1`` (right) or
  ``0`` (left); their values never reach a real token because pad keys are masked.
* An ``attention_mask`` (1 = real token, 0 = pad) is passed only when the batch contains padding
  or when ``explicit_mask=True``. With no mask the model takes its causal-only path, which is the
  path of the batch-size-1 reference.
* Pad positions use ``pad_token_id``. Their logits are discarded.

Chunked prefill runs one request (batch size 1) through the model in consecutive chunks with a
``DynamicCache``; chunk logits are concatenated, so the result covers the same positions as a
single full forward pass.

Inference only: every forward runs under ``torch.inference_mode()`` on a model in eval mode.
"""

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from torch import nn

PaddingSide = Literal["left", "right"]
PADDING_SIDES: tuple[str, ...] = ("left", "right")


@dataclass(frozen=True)
class PackedBatch:
    """Device-independent tensors for one batched forward plus where each request lives."""

    input_ids: torch.Tensor  # (B, L) long
    position_ids: torch.Tensor  # (B, L) long
    attention_mask: (
        torch.Tensor | None
    )  # (B, L) long, or None (no padding, causal only)
    spans: tuple[tuple[int, int], ...]  # per row: [start, stop) of the real tokens
    padding_side: str

    @property
    def batch_size(self) -> int:
        return int(self.input_ids.shape[0])

    @property
    def padded_len(self) -> int:
        return int(self.input_ids.shape[1])

    @property
    def has_padding(self) -> bool:
        return any(stop - start != self.padded_len for start, stop in self.spans)


@dataclass
class BatchOutput:
    """Host copies of each request's logits from one execution, plus measured wall time."""

    logits: list[np.ndarray]  # per row: (T_i, V) float32
    wall_time_s: float


def pack_batch(
    sequences: Sequence[Sequence[int]],
    *,
    padding_side: str = "right",
    pad_to: int | None = None,
    pad_token_id: int = 0,
    explicit_mask: bool = False,
) -> PackedBatch:
    """Pack token sequences into one padded batch (see module docstring for the contract)."""
    if not sequences:
        raise ValueError("At least one sequence is required")
    if padding_side not in PADDING_SIDES:
        raise ValueError(
            f"padding_side must be one of {PADDING_SIDES}, got '{padding_side}'"
        )
    lengths = [len(s) for s in sequences]
    if min(lengths) == 0:
        raise ValueError("Every sequence must contain at least one token")
    longest = max(lengths)
    if pad_to is None:
        pad_to = longest
    if isinstance(pad_to, bool) or not isinstance(pad_to, int) or pad_to < longest:
        raise ValueError(
            f"pad_to must be an int >= the longest sequence ({longest}), got {pad_to!r}"
        )
    if isinstance(pad_token_id, bool) or not isinstance(pad_token_id, int):
        raise TypeError(f"pad_token_id must be an int, got {pad_token_id!r}")

    b = len(sequences)
    ids = torch.full((b, pad_to), pad_token_id, dtype=torch.long)
    pos = torch.zeros((b, pad_to), dtype=torch.long)
    mask = torch.zeros((b, pad_to), dtype=torch.long)
    spans = []
    for row, seq in enumerate(sequences):
        t = len(seq)
        start = 0 if padding_side == "right" else pad_to - t
        ids[row, start : start + t] = torch.tensor(list(seq), dtype=torch.long)
        mask[row, start : start + t] = 1
        if padding_side == "right":
            pos[row] = torch.arange(pad_to)
        else:
            pos[row, start:] = torch.arange(t)
        spans.append((start, start + t))
    packed_mask = mask if (explicit_mask or any(t != pad_to for t in lengths)) else None
    return PackedBatch(ids, pos, packed_mask, tuple(spans), padding_side)


def _model_device(model: nn.Module) -> torch.device:
    return next(model.parameters()).device


def _check_eval(model: nn.Module) -> None:
    if model.training:
        raise RuntimeError("Model must be in eval mode (call model.eval())")


def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()


def run_packed(model: nn.Module, packed: PackedBatch) -> BatchOutput:
    """One teacher-forced forward (no KV cache) of a packed batch; returns per-request logits."""
    _check_eval(model)
    device = _model_device(model)
    kwargs = {
        "input_ids": packed.input_ids.to(device),
        "position_ids": packed.position_ids.to(device),
        "use_cache": False,
    }
    if packed.attention_mask is not None:
        kwargs["attention_mask"] = packed.attention_mask.to(device)
    with torch.inference_mode():
        t0 = time.perf_counter()
        out = model(**kwargs)
        _sync(device)
        wall = time.perf_counter() - t0
        host = out.logits.detach().to("cpu", torch.float32)
        logits = [
            host[row, start:stop].numpy().copy()
            for row, (start, stop) in enumerate(packed.spans)
        ]
    return BatchOutput(logits=logits, wall_time_s=wall)


def cache_keyword(model: nn.Module) -> str:
    """Name of the KV-cache argument of ``model.forward`` (``cache`` or ``past_key_values``)."""
    import inspect

    params = inspect.signature(model.forward).parameters
    for name in ("cache", "past_key_values"):
        if name in params:
            return name
    raise TypeError(
        f"{type(model).__name__}.forward accepts neither 'cache' nor 'past_key_values'"
    )


def run_chunked_prefill(
    model: nn.Module, sequence: Sequence[int], chunk_size: int
) -> BatchOutput:
    """Teacher-forced prefill of one request in chunks of ``chunk_size`` tokens with a KV cache.

    ``chunk_size >= len(sequence)`` performs a single forward call through the cache path
    (``use_cache=True``), which isolates the cache path from chunking. Positions are explicit:
    chunk ``[s, e)`` uses ``position_ids = s .. e-1``.

    The cache keyword is taken from the model's ``forward`` signature (``cache`` in newer
    transformers 5.x, ``past_key_values`` before the rename): an unknown keyword would be
    swallowed by ``**kwargs`` and every chunk would silently run without its prefix. As a
    guard, the cache must hold exactly ``len(sequence)`` tokens afterwards.
    """
    from transformers import DynamicCache

    _check_eval(model)
    if (
        isinstance(chunk_size, bool)
        or not isinstance(chunk_size, int)
        or chunk_size < 1
    ):
        raise ValueError(f"chunk_size must be a positive int, got {chunk_size!r}")
    t = len(sequence)
    if t == 0:
        raise ValueError("sequence must contain at least one token")
    cache_kw = cache_keyword(model)
    device = _model_device(model)
    ids = torch.tensor([list(sequence)], dtype=torch.long, device=device)
    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        cache = DynamicCache(config=model.config)  # type: ignore[arg-type]
        t0 = time.perf_counter()
        for s in range(0, t, chunk_size):
            e = min(s + chunk_size, t)
            out = model(
                input_ids=ids[:, s:e],
                position_ids=torch.arange(s, e, device=device).unsqueeze(0),
                use_cache=True,
                **{cache_kw: cache},
            )
            chunks.append(out.logits[0].detach().to("cpu", torch.float32).numpy())
        _sync(device)
        wall = time.perf_counter() - t0
        cached = cache.get_seq_length()
        del cache
    if cached != t:
        raise RuntimeError(
            f"KV cache holds {cached} tokens after prefilling {t}; the model did not use the "
            f"cache passed as '{cache_kw}'"
        )
    return BatchOutput(logits=[np.concatenate(chunks)], wall_time_s=wall)


def row_invariance_probe(
    module: nn.Module, rows: np.ndarray, row_counts: Sequence[int]
) -> list[dict[str, object]]:
    """Execute a row-wise module (``nn.Linear``, RMSNorm) on ``M`` rows and test whether each
    row's output is bitwise independent of ``M``.

    ``rows`` is a host ``(T, K)`` array of real activations. The reference is the module applied
    to all ``T`` rows as one ``(1, T, K)`` input, which is the shape it sees when the request
    runs alone. For ``M < T`` all ``T`` rows are processed in consecutive slices of at most
    ``M`` rows (the last slice holds ``T mod M`` rows when ``M`` does not divide ``T``), which is
    what chunked prefill does. For ``M >= T`` the rows are repeated cyclically to ``M`` and the
    first ``T`` output rows are compared. Every input is ``(1, rows, K)`` on the module's device
    and dtype; only the row count changes. All ``T`` rows are always compared.
    """
    x = np.asarray(rows)
    if x.ndim != 2 or x.shape[0] == 0:
        raise ValueError(f"rows must have shape (T>0, K), got {x.shape}")
    if any(isinstance(m, bool) or not isinstance(m, int) or m < 1 for m in row_counts):
        raise ValueError(f"row_counts must be positive ints, got {tuple(row_counts)}")
    param = next(module.parameters())
    t = x.shape[0]

    def apply(arr: np.ndarray) -> np.ndarray:
        inp = torch.from_numpy(np.ascontiguousarray(arr)).to(param.device, param.dtype)
        with torch.inference_mode():
            out = module(inp.unsqueeze(0))[0]
            _sync(param.device)
            return out.detach().to("cpu", torch.float32).numpy().copy()

    ref = apply(x)
    results: list[dict[str, object]] = []
    for m in sorted(set(row_counts)):
        if m < t:
            got = np.concatenate([apply(x[s : s + m]) for s in range(0, t, m)])
        else:
            got = apply(x[np.arange(m) % t])[:t]
        equal_rows = int(sum(got[i].tobytes() == ref[i].tobytes() for i in range(t)))
        results.append(
            {
                "rows": m,
                "rows_compared": t,
                "rows_bitwise_equal": equal_rows,
                "bitwise_equal": equal_rows == t,
                "max_abs_diff": float(np.max(np.abs(got.astype(np.float64) - ref))),
            }
        )
    return results
