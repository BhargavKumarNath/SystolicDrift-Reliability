"""v0.4 emulator path through the hook and the model-level experiment, on tiny local models."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from transformers import LlamaConfig, LlamaForCausalLM

from systolic_drift.accumulators import HopperAccumulatorConfig
from systolic_drift.config_sets import CONFIG_SETS, HOPPER_PROMOTION_INTERVALS
from systolic_drift.emulator import EmulatorConfig, MatmulEmulator
from systolic_drift.experiment import (
    ExperimentSpec,
    NamedConfig,
    TokenizedPrompt,
    build_manifest,
    experiment_id,
    run_model_impact,
)
from systolic_drift.intervention import LinearIntervention
from systolic_drift.reporting import flatten_intervention, write_artifacts

HOPPER = EmulatorConfig(
    "fp8_e4m3_tensor", HopperAccumulatorConfig(promotion_interval=32)
)


def _linear(bias: bool = True) -> nn.Linear:
    torch.manual_seed(0)
    return nn.Linear(64, 32, bias=bias).eval()


class TestHookWithEmulator:
    @pytest.mark.parametrize("bias", [True, False])
    def test_output_equals_direct_emulation_plus_bias(self, bias: bool) -> None:
        lin = _linear(bias)
        x = torch.randn(2, 3, 64, generator=torch.Generator().manual_seed(1))
        iv = LinearIntervention(lin, "intervention", config=HOPPER, module_name="lin")
        with torch.inference_mode(), iv.attached():
            out = lin(x)
        a = x.reshape(-1, 64).numpy().astype(np.float32)
        w_t = lin.weight.detach().numpy().T.copy()
        direct = MatmulEmulator(HOPPER).matmul(a, w_t).output
        expected = torch.from_numpy(direct).to(torch.float32).reshape(2, 3, 32)
        if bias:
            expected = expected + lin.bias.detach()
        assert torch.equal(out, expected)
        rec = iv.records[0]
        assert rec.quantized_reference is not None
        assert rec.quantized_reference.shape == (6, 32)
        np.testing.assert_array_equal(
            rec.quantized_reference, MatmulEmulator(HOPPER).quantized_reference(a, w_t)
        )
        assert rec.sim_stats is not None and rec.sim_stats["promotions"] == 6 * 32 * 2

    def test_scales_are_per_call(self) -> None:
        lin = _linear()
        small = torch.randn(1, 4, 64, generator=torch.Generator().manual_seed(2)) * 0.01
        large = small * 1000
        iv = LinearIntervention(lin, "intervention", config=HOPPER)
        with torch.inference_mode(), iv.attached():
            lin(small)
            lin(large)
        r0, r1 = iv.records
        # Per-tensor FP8 scaling is scale-equivariant up to the float32 scale rounding: the
        # second call is quantised with its own amax, not with the first call's scale.
        assert r0.quantized_reference is not None and r1.quantized_reference is not None
        np.testing.assert_allclose(
            r1.quantized_reference, r0.quantized_reference * 1000, rtol=1e-5
        )


@pytest.fixture(scope="module")
def tiny_llama() -> LlamaForCausalLM:
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=True,
    )
    return LlamaForCausalLM(cfg).eval()


def _prompts() -> list[TokenizedPrompt]:
    return [
        TokenizedPrompt("a", (1, 5, 9, 3, 7, 2), "h_a"),
        TokenizedPrompt("b", (4, 4, 8, 15, 16, 23, 42, 0), "h_b"),
    ]


def _pick(*labels: str) -> tuple[NamedConfig, ...]:
    by_label = {c.label: c for c in CONFIG_SETS["v0.4"]}
    return tuple(by_label[x] for x in labels)


class TestExperimentWithEmulators:
    def test_end_to_end(self, tiny_llama: LlamaForCausalLM, tmp_path: Path) -> None:
        configs = _pick(
            "fp8t_fp64acc",
            "fp8t_hopper_nc16",
            "fp8t_hopper_ncinf",
            "mxfp4_fp64acc",
            "nvfp4w2d_fp64acc",
            "bf16_bf16acc_seq_sr",
            "bf16_bf16acc_seq_kahan",
        )
        spec = ExperimentSpec(layers=(1,), projections=("down_proj",), configs=configs)
        prompts = _prompts()
        results = run_model_impact(tiny_llama, prompts, spec)
        assert results["determinism_check"]["passed"]
        assert all(c["passed"] for c in results["control_checks"])
        assert results["intervention_repeat_check"]["passed"]
        rows = {r["config_label"]: r for r in results["interventions"]}
        assert all(
            r["status"] == "ok" and r["upstream_unchanged"] for r in rows.values()
        )

        for label in ("fp8t_fp64acc", "mxfp4_fp64acc", "nvfp4w2d_fp64acc"):
            pe = rows[label]["projection_error"]
            # FP64 accumulation: everything except FP64 BLAS rounding is input quantisation.
            assert pe["accumulation_error"]["rel_l2"] < 1e-12
            assert pe["input_quantization_error"]["rel_l2"] > 1e-4
        same_q = rows["fp8t_fp64acc"]["projection_error"]["input_quantization_error"]
        for label in ("fp8t_hopper_nc16", "fp8t_hopper_ncinf"):
            pe = rows[label]["projection_error"]
            # Identical operands: the input-quantisation term is unchanged by the accumulator.
            assert pe["input_quantization_error"] == same_q
            assert pe["accumulation_error"]["rel_l2"] > 0
        cost = rows["fp8t_hopper_nc16"]["simulated_cost"]
        total_rows = sum(len(p.input_ids) for p in prompts)
        assert cost["promotions"] == total_rows * 32 * (48 // 16)
        assert cost["effective_group_size"] == 16
        assert "total_cycles" not in cost
        kahan = rows["bf16_bf16acc_seq_kahan"]["simulated_cost"]
        assert kahan["adds_per_mac"] == 4 and kahan["num_matmuls"] == 2

        flat = flatten_intervention(rows["fp8t_hopper_nc16"])
        assert flat["cfg_operand_format"] == "fp8_e4m3_tensor"
        assert flat["cfg_accumulator_promotion_interval"] == 16
        assert flat["sim_promotions"] == cost["promotions"]

        manifest = build_manifest(
            model=tiny_llama,
            model_id="local-tiny-llama",
            requested_revision=None,
            resolved_revision=None,
            model_dtype="float32",
            device="cpu",
            prompts=prompts,
            max_seq_len=16,
            spec=spec,
            seed=0,
            deterministic_algorithms=False,
            tokenizer_info={"note": "pre-tokenised test ids"},
        )
        out = write_artifacts(
            results, manifest, tmp_path, experiment_id(manifest), True
        )
        summary = json.loads((out / "summary.json").read_text())
        assert summary["interventions_ok"] == len(configs)
        assert all(
            i["simulated_total_cycles"] is None for i in summary["interventions"]
        )
        man = json.loads((out / "manifest.json").read_text())
        kinds = {c["kind"] for c in man["spec"]["configs"]}
        assert kinds == {"EmulatorConfig"}
        report = (out / "report.md").read_text()
        assert "N_C=16" in report and "hopper-inspired" in report

    def test_invalid_emulator_config_rejected_before_running(self) -> None:
        bad = NamedConfig("bad", EmulatorConfig("int4"), "invalid")
        with pytest.raises(ValueError, match="Unsupported operand format"):
            ExperimentSpec(
                layers=(0,), projections=("q_proj",), configs=(bad,)
            ).validate()


class TestConfigSets:
    def test_sets_validate_and_labels_unique(self) -> None:
        for name, configs in CONFIG_SETS.items():
            labels = [c.label for c in configs]
            assert len(labels) == len(set(labels)), name
            ExperimentSpec(
                layers=(0,), projections=("q_proj",), configs=configs
            ).validate()
        assert len(CONFIG_SETS["v0.4"]) == 18
        assert all(isinstance(c.config, EmulatorConfig) for c in CONFIG_SETS["v0.4"])

    def test_accumulation_sweep_isolates_the_accumulator(self) -> None:
        sweep = CONFIG_SETS["v0.4-accumulation"]
        formats = {c.config.operand_format for c in sweep}  # type: ignore[union-attr]
        assert formats == {"fp8_e4m3_tensor"}
        ncs = [
            c.config.accumulator.promotion_interval  # type: ignore[union-attr]
            for c in sweep
            if isinstance(c.config.accumulator, HopperAccumulatorConfig)  # type: ignore[union-attr]
        ]
        assert tuple(ncs) == HOPPER_PROMOTION_INTERVALS
