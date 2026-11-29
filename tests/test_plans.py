"""Multi-projection execution plans (v0.5 Runtime) on tiny randomly initialised local models."""

import numpy as np
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from systolic_drift import SystolicConfig
from systolic_drift.accumulators import SequentialAccumulatorConfig
from systolic_drift.config_sets import CONFIG_SETS
from systolic_drift.cost import matmul_cost
from systolic_drift.emulator import EmulatorConfig, FP64AccumulatorConfig
from systolic_drift.experiment import (
    ExperimentSpec,
    NamedConfig,
    TokenizedPrompt,
    run_model_impact,
)
from systolic_drift.plans import (
    ExecutionPlan,
    ProjectionUnit,
    decoder_units,
    evaluate_plan,
    run_plan_control,
)
from systolic_drift.runtime import run_forward

BF16_SEQ = NamedConfig(
    "bf16_seq", EmulatorConfig("bf16", SequentialAccumulatorConfig("bf16")), "cheap"
)
FP32_SEQ = NamedConfig(
    "fp32_seq", EmulatorConfig("bf16", SequentialAccumulatorConfig("fp32")), "upgrade"
)
FLOOR = NamedConfig(
    "fp32_fp64", EmulatorConfig("fp32", FP64AccumulatorConfig()), "noise floor"
)


@pytest.fixture(scope="module")
def tiny_llama() -> LlamaForCausalLM:
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=3,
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


def _baseline(model: LlamaForCausalLM) -> list:  # type: ignore[type-arg]
    return [run_forward(model, torch.tensor([p.input_ids])) for p in _prompts()]


def _hooks(model: torch.nn.Module) -> int:
    return sum(len(m._forward_hooks) for m in model.modules())


class TestUnitsAndValidation:
    def test_decoder_units_order_and_scope(self, tiny_llama: LlamaForCausalLM) -> None:
        units = decoder_units(tiny_llama)
        assert len(units) == 3 * 7
        assert units[0].label == "L0.q_proj" and units[-1].label == "L2.down_proj"
        assert [u.label for u in decoder_units(tiny_llama, [2, 0], ["down_proj"])] == [
            "L0.down_proj",
            "L2.down_proj",
        ]
        with pytest.raises(ValueError, match="out of range"):
            decoder_units(tiny_llama, [3])
        with pytest.raises(ValueError, match="Duplicate"):
            decoder_units(tiny_llama, [0, 0])
        with pytest.raises(ValueError, match="Unknown projection"):
            ProjectionUnit.of(0, "qkv_proj")

    def test_invalid_plans(self, tiny_llama: LlamaForCausalLM) -> None:
        scope = decoder_units(tiny_llama, [0])
        u = scope[0]
        outside = ProjectionUnit.of(1, "q_proj")
        with pytest.raises(ValueError, match="outside the scope"):
            ExecutionPlan("p", BF16_SEQ, ((outside, FP32_SEQ),)).validate(scope)
        with pytest.raises(ValueError, match="duplicate override"):
            ExecutionPlan("p", BF16_SEQ, ((u, FP32_SEQ), (u, FLOOR))).validate(scope)
        with pytest.raises(ValueError, match="plan_id"):
            ExecutionPlan("", BF16_SEQ).validate(scope)
        systolic = NamedConfig("sys", SystolicConfig(4, 4), "")
        with pytest.raises(TypeError, match="EmulatorConfig"):
            ExecutionPlan("p", systolic).validate(scope)
        bad = NamedConfig("bad", EmulatorConfig("int4"), "")
        with pytest.raises(ValueError, match="Unsupported operand format"):
            ExecutionPlan("p", bad).validate(scope)
        with pytest.raises(ValueError, match="baseline outputs"):
            evaluate_plan(
                tiny_llama, _prompts(), ExecutionPlan("p", BF16_SEQ), scope, []
            )


class TestExecution:
    def test_control_matches_baseline_bitwise_and_removes_hooks(
        self, tiny_llama: LlamaForCausalLM
    ) -> None:
        base = _baseline(tiny_llama)  # transformers installs its recorder hooks here
        before = _hooks(tiny_llama)
        ctl = run_plan_control(tiny_llama, _prompts(), decoder_units(tiny_llama), base)
        assert ctl["passed"] and ctl["replay_bitwise_exact"]
        assert ctl["logits_max_abs_diff"] == 0.0 and ctl["num_units"] == 21
        assert _hooks(tiny_llama) == before

    def test_single_unit_plan_equals_v02_single_intervention(
        self, tiny_llama: LlamaForCausalLM
    ) -> None:
        """Engine cross-check: a one-unit plan reproduces run_model_impact exactly."""
        base = _baseline(tiny_llama)
        unit = ProjectionUnit.of(1, "down_proj")
        res = evaluate_plan(
            tiny_llama, _prompts(), ExecutionPlan("one", BF16_SEQ), (unit,), base
        )
        v02 = run_model_impact(
            tiny_llama,
            _prompts(),
            ExperimentSpec(
                layers=(1,), projections=("down_proj",), configs=(BF16_SEQ,)
            ),
        )["interventions"][0]
        for key in ("logit_rel_l2", "kl_mean", "kl_max", "greedy_flip_count"):
            assert res["logits"][key] == v02["logits"][key], key
        assert (
            res["units"][0]["accumulation_rel_l2"]
            == v02["projection_error"]["accumulation_error"]["rel_l2"]
        )
        assert (
            res["units"][0]["injected_rel_l2"]
            == v02["projection_error"]["injected_perturbation"]["rel_l2"]
        )
        assert res["upstream_unchanged"]  # layer 0 and embeddings precede layer 1

    def test_full_plan_metrics_cost_and_hooks(
        self, tiny_llama: LlamaForCausalLM
    ) -> None:
        base = _baseline(tiny_llama)
        before = _hooks(tiny_llama)
        scope = decoder_units(tiny_llama)
        cheap = evaluate_plan(
            tiny_llama, _prompts(), ExecutionPlan("cheap", BF16_SEQ), scope, base
        )
        assert _hooks(tiny_llama) == before
        assert cheap["units_in_scope"] == 21 and cheap["units_overridden"] == 0
        assert cheap["logits"]["num_positions"] == 14
        assert cheap["logits"]["kl_mean"] > 0
        assert cheap["upstream_unchanged"]  # embeddings only precede layer 0
        # Exact cost: 8 significand bits per MAC for BF16 sequential everywhere.
        assert cheap["cost"]["acc_add_bits_per_mac"] == 8.0
        assert cheap["cost"]["acc_state_bits_per_output"] == 16.0
        assert cheap["cost"]["weight_bits_per_param"] == 16.0
        expected_macs = sum(
            matmul_cost(BF16_SEQ.config, m, k, n).num_macs  # type: ignore[arg-type]
            for m in (6, 8)
            for k, n in [(16, 16), (16, 8), (16, 8), (16, 16)]
            + [(16, 24), (16, 24), (24, 16)]
            for _ in range(3)
        )
        assert cheap["cost"]["total_num_macs"] == expected_macs

        # Upgrading the whole scope to FP32 accumulation is the uniform upgrade plan.
        over = tuple((u, FP32_SEQ) for u in scope)
        up = evaluate_plan(
            tiny_llama, _prompts(), ExecutionPlan("up", BF16_SEQ, over), scope, base
        )
        assert up["cost"]["acc_add_bits_per_mac"] == 24.0
        assert up["cost"]["overridden_mac_fraction"] == 1.0
        assert up["local_error"]["accumulation"]["max"] < 1e-5
        assert (
            cheap["local_error"]["accumulation"]["median"]
            > 100 * up["local_error"]["accumulation"]["median"]
        )

    def test_selective_override_mixes_configs(
        self, tiny_llama: LlamaForCausalLM
    ) -> None:
        base = _baseline(tiny_llama)
        scope = decoder_units(tiny_llama)
        target = ProjectionUnit.of(2, "down_proj")
        res = evaluate_plan(
            tiny_llama,
            _prompts(),
            ExecutionPlan("sel", BF16_SEQ, ((target, FP32_SEQ),)),
            scope,
            base,
        )
        by_unit = {u["unit"]: u for u in res["units"]}
        assert by_unit["L2.down_proj"]["config_label"] == "fp32_seq"
        assert by_unit["L2.down_proj"]["overridden"]
        assert by_unit["L0.q_proj"]["config_label"] == "bf16_seq"
        assert res["overridden_units"] == ["L2.down_proj"]
        frac = res["cost"]["overridden_mac_fraction"]
        assert 0 < frac < 1
        assert res["cost"]["acc_add_bits_per_mac"] == pytest.approx(8 + 16 * frac)

    def test_no_stale_records_and_repeatable(
        self, tiny_llama: LlamaForCausalLM
    ) -> None:
        base = _baseline(tiny_llama)
        scope = decoder_units(tiny_llama, [0, 2])
        plan = ExecutionPlan("p", BF16_SEQ)
        r1 = evaluate_plan(tiny_llama, _prompts(), plan, scope, base, keep_outputs=True)
        r2 = evaluate_plan(tiny_llama, _prompts(), plan, scope, base, keep_outputs=True)
        for a, b in zip(r1["_outputs"], r2["_outputs"], strict=True):
            np.testing.assert_array_equal(a.logits, b.logits)
        assert r1["logits"] == r2["logits"]
        # Prompts of different lengths (6 and 8 tokens) were each captured exactly once.
        assert r1["cost"]["total_outputs"] == sum(
            (6 + 8) * n for n in (16, 8, 8, 16, 24, 24, 16) for _ in range(2)
        )

    def test_hooks_removed_when_forward_raises(
        self, tiny_llama: LlamaForCausalLM
    ) -> None:
        _baseline(tiny_llama)
        before = _hooks(tiny_llama)
        scope = decoder_units(tiny_llama, [0])
        bad = [TokenizedPrompt("x", (1, 2), "h")]
        base = [run_forward(tiny_llama, torch.tensor([[1, 2]]))]
        # Non-finite activations make the accumulator raise inside the hook.
        original = tiny_llama.model.embed_tokens.weight.data[1, 0].item()
        tiny_llama.model.embed_tokens.weight.data[1, 0] = float("inf")
        try:
            with pytest.raises(ValueError, match="finite"):
                evaluate_plan(
                    tiny_llama, bad, ExecutionPlan("p", BF16_SEQ), scope, base
                )
        finally:
            tiny_llama.model.embed_tokens.weight.data[1, 0] = original
        assert _hooks(tiny_llama) == before

    def test_config_sets_weight_formats_are_valid(self) -> None:
        for c in CONFIG_SETS["v0.5-weight-formats"]:
            assert isinstance(c.config, EmulatorConfig)
            assert c.config.activation_format == "bf16"
            c.config.validate()
