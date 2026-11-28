"""Hook mechanics tests on small locally constructed torch modules (no downloads)."""

import numpy as np
import pytest
import torch
from torch import nn

from systolic_drift import SystolicArraySimulator, SystolicConfig
from systolic_drift.intervention import (
    InterventionMode,
    LinearIntervention,
    UnsupportedModuleError,
)

CFG = SystolicConfig(
    array_rows=4,
    array_cols=4,
    dataflow="weight_stationary",
    loop_order="M-N-K",
    input_dtype="bf16",
    acc_dtype="bf16",
)


class TwoLayer(nn.Module):
    def __init__(self, bias: bool = True) -> None:
        super().__init__()
        self.proj = nn.Linear(6, 5, bias=bias)
        self.head = nn.Linear(5, 3, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(torch.tanh(self.proj(x)))


def _model(bias: bool = True, seed: int = 0) -> TwoLayer:
    torch.manual_seed(seed)
    return TwoLayer(bias=bias).eval()


def _x(shape: tuple[int, ...] = (2, 3, 6), seed: int = 1) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g)


def _direct_sim(module: nn.Linear, x: torch.Tensor, cfg: SystolicConfig) -> np.ndarray:
    a = x.reshape(-1, x.shape[-1]).numpy().astype(np.float32)
    w_t = module.weight.detach().numpy().T.copy()
    return SystolicArraySimulator(cfg).matmul(a, w_t).output


class TestControlMode:
    def test_noop_hook_returns_exact_original_output(self) -> None:
        model = _model()
        x = _x()
        with torch.inference_mode():
            ref_proj = model.proj(x)
            ref_out = model(x)
            iv = LinearIntervention(
                model.proj, InterventionMode.CONTROL, module_name="proj"
            )
            with iv.attached():
                ctrl_proj = model.proj(x)
                ctrl_out = model(x)
        assert torch.equal(ctrl_proj, ref_proj)
        assert torch.equal(ctrl_out, ref_out)
        assert len(iv.records) == 2
        np.testing.assert_array_equal(
            iv.records[0].replacement_output, iv.records[0].original_output
        )

    def test_control_rejects_config(self) -> None:
        with pytest.raises(ValueError, match="control mode"):
            LinearIntervention(_model().proj, "control", config=CFG)


class TestInterventionMode:
    def test_output_equals_direct_systolic_matmul_plus_bias(self) -> None:
        model = _model(bias=True)
        x = _x()
        iv = LinearIntervention(model.proj, "intervention", config=CFG)
        with torch.inference_mode(), iv.attached():
            out = model.proj(x)
        expected = _direct_sim(model.proj, x, CFG) + model.proj.bias.detach().numpy()
        np.testing.assert_array_equal(
            out.reshape(-1, 5).numpy(), expected.astype(np.float32)
        )
        np.testing.assert_array_equal(
            iv.records[0].simulated_matmul, _direct_sim(model.proj, x, CFG)
        )

    def test_flatten_and_restore_preserve_row_ordering_for_3d_input(self) -> None:
        model = _model(bias=False)
        x = _x((2, 3, 6))
        iv = LinearIntervention(model.proj, "intervention", config=CFG)
        with torch.inference_mode(), iv.attached():
            out = model.proj(x)
        assert out.shape == (2, 3, 5)
        # Each [b, s] row must equal the simulator applied to that row alone.
        for b in range(2):
            for s in range(3):
                row = _direct_sim(model.proj, x[b, s : s + 1], CFG)
                np.testing.assert_array_equal(out[b, s].numpy(), row[0])

    def test_weight_transposition_and_output_shape(self) -> None:
        lin = nn.Linear(7, 2, bias=False)
        with torch.no_grad():
            lin.weight.copy_(torch.arange(14, dtype=torch.float32).reshape(2, 7) / 8.0)
        iv = LinearIntervention(lin, "intervention", config=CFG)
        assert iv.weight_t.shape == (7, 2)
        np.testing.assert_array_equal(iv.weight_t, lin.weight.detach().numpy().T)
        x = torch.ones(4, 7)
        with torch.inference_mode(), iv.attached():
            out = lin(x)
        assert out.shape == (4, 2)
        # Small integers / 8 are exact in bf16: the result must be the exact row sums.
        np.testing.assert_array_equal(
            out.numpy(), np.tile([21.0 / 8.0, 70.0 / 8.0], (4, 1))
        )

    def test_bias_is_added_exactly_once(self) -> None:
        lin = nn.Linear(4, 3, bias=True)
        with torch.no_grad():
            lin.weight.zero_()
            lin.bias.copy_(torch.tensor([1.0, -2.0, 0.5]))
        iv = LinearIntervention(lin, "intervention", config=CFG)
        with torch.inference_mode(), iv.attached():
            out = lin(torch.randn(5, 4))
        # Zero weights: the output is exactly the bias. Twice-added bias would give 2b.
        np.testing.assert_array_equal(out.numpy(), np.tile([1.0, -2.0, 0.5], (5, 1)))

    def test_high_precision_injection_matches_original_closely(self) -> None:
        model = _model(bias=True)
        x = _x((3, 6))
        cfg = SystolicConfig(4, 4, input_dtype="fp32", acc_dtype="fp64")
        iv = LinearIntervention(model.proj, "intervention", config=cfg)
        with torch.inference_mode():
            ref = model.proj(x)
            with iv.attached():
                out = model.proj(x)
        torch.testing.assert_close(out, ref, rtol=1e-6, atol=1e-6)

    def test_bf16_module_dtype_is_preserved(self) -> None:
        lin = nn.Linear(8, 4, bias=True).to(torch.bfloat16)
        iv = LinearIntervention(lin, "intervention", config=CFG)
        with torch.inference_mode(), iv.attached():
            out = lin(torch.randn(2, 8, dtype=torch.bfloat16))
        assert out.dtype == torch.bfloat16

    def test_requires_config_and_quantized_inputs(self) -> None:
        lin = nn.Linear(4, 4)
        with pytest.raises(ValueError, match="requires a SystolicConfig"):
            LinearIntervention(lin, "intervention")
        bad = SystolicConfig(4, 4, quantize_inputs=False)
        with pytest.raises(ValueError, match="quantize_inputs"):
            LinearIntervention(lin, "intervention", config=bad)

    def test_invalid_systolic_config_is_rejected(self) -> None:
        lin = nn.Linear(4, 4)
        with pytest.raises(ValueError, match="Unsupported"):
            LinearIntervention(
                lin, "intervention", config=SystolicConfig(4, 4, acc_dtype="fp8")
            )
        with pytest.raises(ValueError, match="dataflow"):
            LinearIntervention(
                lin, "intervention", config=SystolicConfig(dataflow="row")
            )  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            LinearIntervention(lin, "nonsense_mode")


class TestHookLifecycle:
    def test_hook_is_removed_and_does_not_leak(self) -> None:
        model = _model()
        x = _x()
        with torch.inference_mode():
            ref = model(x)
            iv = LinearIntervention(model.proj, "intervention", config=CFG)
            with iv.attached():
                perturbed = model(x)
            after = model(x)
        assert not torch.equal(perturbed, ref)
        assert torch.equal(after, ref)
        assert len(model.proj._forward_hooks) == 0
        assert not iv.is_attached

    def test_hook_is_removed_when_forward_raises(self) -> None:
        model = _model()
        iv = LinearIntervention(model.proj, "control")
        with (
            pytest.raises(ValueError, match="in_features"),
            torch.inference_mode(),
            iv.attached(),
        ):
            model.proj.forward = lambda _x: torch.zeros(1, 5)  # type: ignore[method-assign]
            model.proj(torch.zeros(1, 9))
        assert len(model.proj._forward_hooks) == 0

    def test_double_attach_rejected(self) -> None:
        iv = LinearIntervention(_model().proj, "control")
        with (
            iv.attached(),
            pytest.raises(RuntimeError, match="already attached"),
            iv.attached(),
        ):
            pass

    def test_records_are_per_call_and_cleared_between_runs(self) -> None:
        model = _model()
        x1, x2 = _x(seed=1), _x(seed=2)
        iv = LinearIntervention(model.proj, "intervention", config=CFG)
        with torch.inference_mode():
            with iv.attached():
                out1 = model.proj(x1)
                out2 = model.proj(x2)
            assert len(iv.records) == 2
            np.testing.assert_array_equal(
                iv.records[0].activation, x1.reshape(-1, 6).numpy()
            )
            np.testing.assert_array_equal(
                iv.records[1].activation, x2.reshape(-1, 6).numpy()
            )
            assert not torch.equal(out1, out2)
            with iv.attached():
                model.proj(x2)
        # Re-attaching clears earlier captures: only the new call is visible.
        assert len(iv.records) == 1
        np.testing.assert_array_equal(
            iv.records[0].activation, x2.reshape(-1, 6).numpy()
        )

    def test_repeated_interventions_are_bitwise_reproducible(self) -> None:
        model = _model()
        x = _x()
        outs = []
        for _ in range(2):
            iv = LinearIntervention(model.proj, "intervention", config=CFG)
            with torch.inference_mode(), iv.attached():
                outs.append(model(x))
        assert torch.equal(outs[0], outs[1])


class TestUnsupportedStructures:
    def test_non_linear_module_rejected(self) -> None:
        with pytest.raises(UnsupportedModuleError, match="only plain torch.nn.Linear"):
            LinearIntervention(nn.Conv1d(2, 2, 1), "control", module_name="conv")

    def test_linear_subclass_rejected(self) -> None:
        class MyLinear(nn.Linear):
            pass

        with pytest.raises(UnsupportedModuleError, match="MyLinear"):
            LinearIntervention(MyLinear(2, 2), "control")

    def test_autograd_tracked_call_rejected(self) -> None:
        lin = nn.Linear(3, 3)
        iv = LinearIntervention(lin, "intervention", config=CFG)
        with iv.attached(), pytest.raises(RuntimeError, match="inference-only"):
            lin(torch.randn(2, 3))

    def test_keyword_input_rejected(self) -> None:
        lin = nn.Linear(3, 3)
        iv = LinearIntervention(lin, "control")
        with (
            torch.inference_mode(),
            iv.attached(),
            pytest.raises(UnsupportedModuleError),
        ):
            lin(input=torch.randn(2, 3))

    def test_integer_input_rejected(self) -> None:
        lin = nn.Linear(3, 3)
        iv = LinearIntervention(lin, "control")
        lin.forward = lambda x: x.float() @ lin.weight.T  # type: ignore[method-assign]
        with (
            torch.inference_mode(),
            iv.attached(),
            pytest.raises(UnsupportedModuleError),
        ):
            lin(torch.ones(2, 3, dtype=torch.int64))
