"""Model runtime: load a supported causal LM, locate projections, run teacher-forced forwards.

Supported structure (v0.2)
--------------------------
Only Hugging Face Llama-family decoders (``config.model_type == "llama"``, e.g. SmolLM2) are
supported. Projections are located by explicit module paths, never by fuzzy name matching::

    model.model.layers[i].self_attn.{q_proj,k_proj,v_proj,o_proj}
    model.model.layers[i].mlp.{gate_proj,up_proj,down_proj}

Each must be a plain ``torch.nn.Linear``. Anything else raises ``UnsupportedModelError``.

Hidden-state semantics (verified against transformers 5.x Llama, see tests)
---------------------------------------------------------------------------
With ``output_hidden_states=True`` the model returns ``L + 1`` tensors: index 0 is the token
embedding output, index ``i`` (``1 <= i < L``) is the output of decoder layer ``i - 1``, and
index ``L`` is the final RMSNorm applied to the output of decoder layer ``L - 1`` (the tensor fed
to ``lm_head``).
"""

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn

from systolic_drift.errors import ModelLoadError, UsageError

SUPPORTED_MODEL_TYPES = ("llama",)

PROJECTION_PATHS: dict[str, str] = {
    "q_proj": "self_attn.q_proj",
    "k_proj": "self_attn.k_proj",
    "v_proj": "self_attn.v_proj",
    "o_proj": "self_attn.o_proj",
    "gate_proj": "mlp.gate_proj",
    "up_proj": "mlp.up_proj",
    "down_proj": "mlp.down_proj",
}

SUPPORTED_DEVICES = ("cpu", "mps")
SUPPORTED_MODEL_DTYPES: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}


class UnsupportedModelError(ValueError):
    """Raised when a model, layer or projection is outside the verified support matrix."""


@dataclass(frozen=True)
class ProjectionTarget:
    """A resolved projection inside a supported model."""

    layer_idx: int
    projection: str
    module_name: str
    module: nn.Linear


@dataclass
class ForwardOutput:
    """Host copies of one teacher-forced forward pass for a single sequence (batch size 1)."""

    logits: np.ndarray  # (T, V) float32
    hidden_states: list[np.ndarray]  # L + 1 entries of (T, H) float32
    wall_time_s: float


def num_decoder_layers(model: nn.Module) -> int:
    """Validate the model structure and return its decoder layer count."""
    config = getattr(model, "config", None)
    model_type = getattr(config, "model_type", None)
    if model_type not in SUPPORTED_MODEL_TYPES:
        raise UnsupportedModelError(
            f"model_type '{model_type}' is not supported; supported: {SUPPORTED_MODEL_TYPES}. "
            "Other architectures need an explicitly tested adapter."
        )
    layers = getattr(getattr(model, "model", None), "layers", None)
    if not isinstance(layers, nn.ModuleList) or len(layers) == 0:
        raise UnsupportedModelError(
            "Expected decoder layers at model.model.layers (ModuleList)"
        )
    return len(layers)


def resolve_projection(
    model: nn.Module, layer_idx: int, projection: str
) -> ProjectionTarget:
    """Locate ``model.model.layers[layer_idx].<projection path>`` and verify it is nn.Linear."""
    n_layers = num_decoder_layers(model)
    if projection not in PROJECTION_PATHS:
        raise UnsupportedModelError(
            f"Unknown projection '{projection}'; supported: {tuple(PROJECTION_PATHS)}"
        )
    if isinstance(layer_idx, bool) or not isinstance(layer_idx, int):
        raise UnsupportedModelError(f"layer_idx must be an int, got {layer_idx!r}")
    if not (0 <= layer_idx < n_layers):
        raise UnsupportedModelError(
            f"layer_idx {layer_idx} out of range [0, {n_layers - 1}]"
        )

    module_name = f"model.layers.{layer_idx}.{PROJECTION_PATHS[projection]}"
    module: Any = model.model.layers[layer_idx]  # type: ignore[union-attr]
    for part in PROJECTION_PATHS[projection].split("."):
        if not hasattr(module, part):
            raise UnsupportedModelError(
                f"Module '{module_name}' not found (missing '{part}')"
            )
        module = getattr(module, part)
    if type(module) is not nn.Linear:
        raise UnsupportedModelError(
            f"'{module_name}' is {type(module).__name__}, not a plain torch.nn.Linear"
        )
    return ProjectionTarget(layer_idx, projection, module_name, module)


def run_forward(model: nn.Module, input_ids: torch.Tensor) -> ForwardOutput:
    """Run one teacher-forced forward pass (no KV cache) and copy logits/hidden states to host.

    ``input_ids`` must have shape ``(1, T)``: v0.2 evaluates one sequence per forward pass so no
    padding or attention-mask effects enter the comparison.
    """
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
        raise ValueError(
            f"input_ids must have shape (1, T>0), got {tuple(input_ids.shape)}"
        )
    if model.training:
        raise RuntimeError("Model must be in eval mode (call model.eval())")
    device = next(model.parameters()).device
    ids = input_ids.to(device)
    with torch.inference_mode():
        t0 = time.perf_counter()
        out = model(input_ids=ids, use_cache=False, output_hidden_states=True)
        if device.type == "mps":
            torch.mps.synchronize()
        wall = time.perf_counter() - t0
        logits = out.logits[0].detach().to("cpu", torch.float32).numpy().copy()
        hidden = [
            h[0].detach().to("cpu", torch.float32).numpy().copy()
            for h in out.hidden_states
        ]
    return ForwardOutput(logits=logits, hidden_states=hidden, wall_time_s=wall)


def hidden_state_label(index: int, num_layers: int) -> str:
    """Human-readable meaning of ``hidden_states[index]`` (see module docstring)."""
    if index == 0:
        return "embeddings"
    if index == num_layers:
        return f"final_norm(layer_{num_layers - 1})"
    return f"layer_{index - 1}"


def resolve_device(device: str) -> torch.device:
    """Validate a device string; MPS must be available, CUDA is never assumed."""
    if device not in SUPPORTED_DEVICES:
        raise UsageError(
            f"Unsupported device '{device}'; supported: {SUPPORTED_DEVICES}"
        )
    if device == "mps" and not torch.backends.mps.is_available():
        raise UsageError(
            "device='mps' requested but torch.backends.mps.is_available() is False"
        )
    return torch.device(device)


def resolve_model_revision(model_id: str, revision: str | None) -> str | None:
    """Return the commit hash of a cached Hub snapshot, or ``None`` if it cannot be resolved.

    Resolution is offline: it inspects the path of the cached ``config.json`` (``.../snapshots/
    <commit>/config.json``). Local checkpoint directories have no Hub revision.
    """
    from pathlib import Path

    from huggingface_hub import try_to_load_from_cache

    if Path(model_id).is_dir():
        return None
    cached = try_to_load_from_cache(model_id, "config.json", revision=revision)
    if not isinstance(cached, str):
        return None
    parts = Path(cached).parts
    if len(parts) >= 3 and parts[-3] == "snapshots":
        return parts[-2]
    return None


def load_tokenizer(model_id: str, revision: str | None) -> Any:
    """Load the tokenizer that belongs to a model identifier or local checkpoint."""
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(model_id, revision=revision)
    except (OSError, ValueError) as exc:
        raise ModelLoadError(model_id) from exc


def tokenizer_metadata(tokenizer: Any) -> dict[str, Any]:
    """Tokenizer fields recorded in experiment manifests."""
    return {
        "class": type(tokenizer).__name__,
        "add_special_tokens": True,
        "bos_token_id": getattr(tokenizer, "bos_token_id", None),
        "pad_token_id": getattr(tokenizer, "pad_token_id", None),
        "eos_token_id": getattr(tokenizer, "eos_token_id", None),
    }


def load_hf_model(
    model_id: str,
    revision: str | None,
    dtype: str,
    device: str,
) -> tuple[nn.Module, Any]:
    """Load a supported causal LM and its tokenizer in eval mode on the requested device."""
    from transformers import AutoModelForCausalLM

    if dtype not in SUPPORTED_MODEL_DTYPES:
        raise UsageError(
            f"Unsupported model dtype '{dtype}'; supported: {tuple(SUPPORTED_MODEL_DTYPES)}"
        )
    dev = resolve_device(device)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, revision=revision, dtype=SUPPORTED_MODEL_DTYPES[dtype]
        )
    except (OSError, ValueError) as exc:
        raise ModelLoadError(model_id) from exc
    model.eval()
    num_decoder_layers(model)  # fail fast on unsupported architectures
    model.to(dev)
    return model, load_tokenizer(model_id, revision)
