"""Forward-hook intervention on a single ``torch.nn.Linear`` projection.

Numerical contract (inference only)
-----------------------------------
For a captured input ``x`` of shape ``[..., K]`` and a linear module with weight ``W`` of shape
``(N, K)`` and optional bias ``b``:

1. ``A = x.reshape(-1, K)`` in row-major order, copied to host and upcast to float32 (an exact
   conversion for fp32/bf16/fp16 inputs; float64 inputs are kept as float64).
2. ``B = W.T`` as a contiguous host copy of shape ``(K, N)``, made once when the hook is created.
3. ``C = SystolicArraySimulator(config).matmul(A, B)``. Operands are quantised once to
   ``config.input_dtype`` inside the simulator, every MAC is rounded in ``config.acc_dtype``.
   With an :class:`~systolic_drift.emulator.EmulatorConfig` (v0.4), ``C = MatmulEmulator(config)
   .matmul(A, B)`` instead: operands are quantised to the declared (block-scaled) formats
   per call, so per-tensor and per-block scales come from this call's activation, and the FP64
   product of the same quantised operands is recorded as ``quantized_reference``.
4. ``C`` is cast to the module output dtype (one explicit rounding step when ``acc_dtype`` is
   wider than the output dtype), moved to the module device and reshaped to ``[..., N]``.
5. The bias is added exactly once, afterwards, in the module output dtype on the module device.
   The simulator never sees the bias.

The ``control`` mode routes a host copy of the module's original output through the same
restore path (steps 4 and the reshape) without changing any value, which verifies that capture,
host transfer and restoration are value-preserving. ``intervention`` mode returns ``C + b``.

The hook raises on structures it does not understand instead of silently passing them through:
non-``nn.Linear`` modules, keyword or multiple inputs, non-tensor outputs, unexpected shapes,
non-floating dtypes and autograd-tracked outputs.
"""

import time
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np
import torch
from torch import nn

from systolic_drift.emulator import EmulatorConfig, MatmulEmulator
from systolic_drift.simulator import (
    SimulationStats,
    SystolicArraySimulator,
    SystolicConfig,
)


class UnsupportedModuleError(TypeError):
    """Raised when a module or its call signature cannot be intervened on safely."""


class InterventionMode(str, Enum):
    """Execution mode of a hooked projection."""

    CONTROL = "control"
    INTERVENTION = "intervention"


_FLOAT_DTYPES = (torch.float32, torch.float16, torch.bfloat16, torch.float64)


@dataclass
class ProjectionCallRecord:
    """Host copies captured from one call of the hooked projection.

    Arrays are small ``(M, K)`` / ``(M, N)`` matrices for the projection only. They are kept so
    the analysis layer can compute metrics after the forward pass, and are released with the
    record.
    """

    call_index: int
    input_shape: tuple[int, ...]
    output_shape: tuple[int, ...]
    activation: np.ndarray
    original_output: np.ndarray
    replacement_output: np.ndarray
    simulated_matmul: np.ndarray | None
    sim_stats: SimulationStats | dict[str, Any] | None
    sim_wall_time_s: float | None
    quantized_reference: np.ndarray | None = None


def _to_host_matrix(t: torch.Tensor) -> np.ndarray:
    """Explicit device-to-host copy, flattened to 2-D in row-major order, without rounding."""
    host_dtype = torch.float64 if t.dtype == torch.float64 else torch.float32
    x = t.detach().to(device="cpu", dtype=host_dtype)
    return x.reshape(-1, x.shape[-1]).numpy().copy()


def _restore(matrix: np.ndarray, like: torch.Tensor) -> torch.Tensor:
    """Host-to-device copy of a 2-D result into the dtype, device and shape of ``like``."""
    out = torch.from_numpy(np.ascontiguousarray(matrix)).to(
        device=like.device, dtype=like.dtype
    )
    return out.reshape(like.shape)


class LinearIntervention:
    """Hook one ``nn.Linear`` and either replay (control) or replace (intervention) its output."""

    def __init__(
        self,
        module: nn.Module,
        mode: InterventionMode | str,
        config: SystolicConfig | EmulatorConfig | None = None,
        module_name: str = "<module>",
    ) -> None:
        if type(module) is not nn.Linear:
            raise UnsupportedModuleError(
                f"'{module_name}' is {type(module).__module__}.{type(module).__name__}; only "
                "plain torch.nn.Linear is supported. Subclasses (quantised, LoRA or fused "
                "linears) may implement a different forward and are rejected rather than guessed."
            )
        self.mode = InterventionMode(mode)
        self.module = module
        self.module_name = module_name
        self.in_features = module.in_features
        self.out_features = module.out_features

        self.simulator: SystolicArraySimulator | MatmulEmulator | None = None
        self.config = config
        if self.mode is InterventionMode.INTERVENTION:
            if config is None:
                raise ValueError(
                    "intervention mode requires a SystolicConfig or EmulatorConfig"
                )
            if isinstance(config, EmulatorConfig):
                self.simulator = MatmulEmulator(config)
            elif not config.quantize_inputs:
                raise ValueError(
                    "SystolicConfig.quantize_inputs=False would ignore input_dtype; the model "
                    "experiment requires operands to be quantised to the declared input_dtype"
                )
            else:
                self.simulator = SystolicArraySimulator(config)
        elif config is not None:
            raise ValueError(
                "control mode does not use an arithmetic config; pass config=None"
            )

        w = module.weight.detach()
        if w.dtype not in _FLOAT_DTYPES:
            raise UnsupportedModuleError(
                f"'{module_name}' weight dtype {w.dtype} is unsupported"
            )
        w_host_dtype = torch.float64 if w.dtype == torch.float64 else torch.float32
        self.weight_t = (
            w.to(device="cpu", dtype=w_host_dtype).t().contiguous().numpy().copy()
        )
        self.bias_host = (
            None
            if module.bias is None
            else module.bias.detach()
            .to(device="cpu", dtype=torch.float64)
            .numpy()
            .copy()
        )

        self.records: list[ProjectionCallRecord] = []
        self._handle: Any = None

    @property
    def is_attached(self) -> bool:
        return self._handle is not None

    def clear(self) -> None:
        """Drop captured records so the next forward pass cannot see stale tensors."""
        self.records.clear()

    @contextmanager
    def attached(self) -> Generator["LinearIntervention"]:
        """Install the hook for the duration of the block and always remove it afterwards."""
        if self._handle is not None:
            raise RuntimeError(
                f"Intervention on '{self.module_name}' is already attached"
            )
        self.clear()
        self._handle = self.module.register_forward_hook(self._hook)
        try:
            yield self
        finally:
            self._handle.remove()
            self._handle = None

    def _validate_call(self, inputs: tuple[Any, ...], output: Any) -> torch.Tensor:
        if len(inputs) != 1 or not isinstance(inputs[0], torch.Tensor):
            raise UnsupportedModuleError(
                f"'{self.module_name}' was called with {len(inputs)} positional inputs; expected "
                "exactly one tensor (keyword-argument calls are not captured by forward hooks)"
            )
        if not isinstance(output, torch.Tensor):
            raise UnsupportedModuleError(
                f"'{self.module_name}' returned {type(output).__name__}; expected a Tensor"
            )
        x = inputs[0]
        if x.dtype not in _FLOAT_DTYPES or output.dtype not in _FLOAT_DTYPES:
            raise UnsupportedModuleError(
                f"'{self.module_name}' has non-floating dtypes (input {x.dtype}, output "
                f"{output.dtype})"
            )
        if x.ndim < 1 or x.shape[-1] != self.in_features:
            raise ValueError(
                f"'{self.module_name}' input shape {tuple(x.shape)} does not end in "
                f"in_features={self.in_features}"
            )
        expected = (*x.shape[:-1], self.out_features)
        if tuple(output.shape) != expected:
            raise ValueError(
                f"'{self.module_name}' output shape {tuple(output.shape)} != expected {expected}"
            )
        if output.requires_grad:
            raise RuntimeError(
                "Interventions are inference-only; run the model under torch.inference_mode() "
                "or torch.no_grad()"
            )
        return x

    def _hook(
        self, _module: nn.Module, inputs: tuple[Any, ...], output: Any
    ) -> torch.Tensor:
        x = self._validate_call(inputs, output)
        activation = _to_host_matrix(x)
        original = _to_host_matrix(output)

        if self.mode is InterventionMode.CONTROL:
            replacement = _restore(original, output)
            record = ProjectionCallRecord(
                call_index=len(self.records),
                input_shape=tuple(x.shape),
                output_shape=tuple(output.shape),
                activation=activation,
                original_output=original,
                replacement_output=_to_host_matrix(replacement),
                simulated_matmul=None,
                sim_stats=None,
                sim_wall_time_s=None,
            )
            self.records.append(record)
            return replacement

        assert self.simulator is not None
        t0 = time.perf_counter()
        sim = self.simulator.matmul(activation, self.weight_t)
        sim_wall = time.perf_counter() - t0
        quantized_ref = (
            self.simulator.quantized_reference(activation, self.weight_t)
            if isinstance(self.simulator, MatmulEmulator)
            else None
        )

        replacement = _restore(sim.output, output)
        if self.module.bias is not None:
            replacement = replacement + self.module.bias.to(dtype=output.dtype)

        self.records.append(
            ProjectionCallRecord(
                call_index=len(self.records),
                input_shape=tuple(x.shape),
                output_shape=tuple(output.shape),
                activation=activation,
                original_output=original,
                replacement_output=_to_host_matrix(replacement),
                simulated_matmul=sim.output,
                sim_stats=sim.stats,
                sim_wall_time_s=sim_wall,
                quantized_reference=quantized_ref,
            )
        )
        return replacement
