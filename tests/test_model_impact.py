"""Runtime and experiment integration tests on tiny randomly initialised local models."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel, LlamaConfig, LlamaForCausalLM

from systolic_drift import SystolicConfig
from systolic_drift.experiment import (
    DEFAULT_CONFIGS,
    ExperimentSpec,
    NamedConfig,
    Prompt,
    TokenizedPrompt,
    build_manifest,
    check_agreement,
    experiment_id,
    load_prompts_jsonl,
    run_model_impact,
)
from systolic_drift.intervention import LinearIntervention
from systolic_drift.reporting import write_artifacts
from systolic_drift.runtime import (
    UnsupportedModelError,
    resolve_projection,
    run_forward,
)

NUM_LAYERS = 3
SMALL_CFG = NamedConfig(
    "bf16_bf16_ws4",
    SystolicConfig(
        4, 4, "weight_stationary", "M-N-K", input_dtype="bf16", acc_dtype="bf16"
    ),
    "test config",
)
NEAR_EXACT = NamedConfig(
    "fp32_fp64_ws4",
    SystolicConfig(
        4, 4, "weight_stationary", "M-N-K", input_dtype="fp32", acc_dtype="fp64"
    ),
    "test config",
)


@pytest.fixture(scope="module")
def tiny_llama() -> LlamaForCausalLM:
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=NUM_LAYERS,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=True,
    )
    return LlamaForCausalLM(cfg).eval()


def _hook_counts(model: torch.nn.Module) -> dict[str, tuple[int, int]]:
    """Forward and pre-forward hook counts per module (transformers adds recorder hooks)."""
    return {
        n: (len(m._forward_hooks), len(m._forward_pre_hooks))
        for n, m in model.named_modules()
    }


def _prompts() -> list[TokenizedPrompt]:
    return [
        TokenizedPrompt("a", (1, 5, 9, 3, 7, 2), "h_a"),
        TokenizedPrompt("b", (4, 4, 8, 15, 16, 23, 42, 0), "h_b"),
    ]


class TestRuntime:
    def test_resolve_projection_paths(self, tiny_llama: LlamaForCausalLM) -> None:
        t = resolve_projection(tiny_llama, 1, "down_proj")
        assert t.module_name == "model.layers.1.mlp.down_proj"
        assert t.module is tiny_llama.model.layers[1].mlp.down_proj
        assert resolve_projection(tiny_llama, 0, "k_proj").module.out_features == 8

    def test_invalid_layer_and_projection(self, tiny_llama: LlamaForCausalLM) -> None:
        with pytest.raises(UnsupportedModelError, match="out of range"):
            resolve_projection(tiny_llama, NUM_LAYERS, "q_proj")
        with pytest.raises(UnsupportedModelError, match="out of range"):
            resolve_projection(tiny_llama, -1, "q_proj")
        with pytest.raises(UnsupportedModelError, match="Unknown projection"):
            resolve_projection(tiny_llama, 0, "qkv_proj")
        with pytest.raises(UnsupportedModelError, match="must be an int"):
            resolve_projection(tiny_llama, "1", "q_proj")  # type: ignore[arg-type]

    def test_unsupported_architecture(self) -> None:
        gpt2 = GPT2LMHeadModel(
            GPT2Config(n_layer=1, n_embd=8, n_head=2, vocab_size=32)
        ).eval()
        with pytest.raises(UnsupportedModelError, match="model_type 'gpt2'"):
            resolve_projection(gpt2, 0, "q_proj")
        with pytest.raises(UnsupportedModelError):
            run_model_impact(
                gpt2, _prompts(), ExperimentSpec((0,), ("q_proj",), (SMALL_CFG,))
            )

    def test_replaced_module_structure_rejected(
        self, tiny_llama: LlamaForCausalLM
    ) -> None:
        torch.manual_seed(0)
        model = LlamaForCausalLM(tiny_llama.config).eval()
        model.model.layers[0].self_attn.q_proj = torch.nn.Identity()  # type: ignore[assignment]
        with pytest.raises(UnsupportedModelError, match="not a plain torch.nn.Linear"):
            resolve_projection(model, 0, "q_proj")

    def test_hidden_state_semantics(self, tiny_llama: LlamaForCausalLM) -> None:
        ids = torch.tensor([[1, 2, 3, 4]])
        out = run_forward(tiny_llama, ids)
        assert len(out.hidden_states) == NUM_LAYERS + 1
        with torch.inference_mode():
            final = torch.from_numpy(out.hidden_states[-1])
            np.testing.assert_allclose(
                tiny_llama.lm_head(final).numpy(), out.logits, atol=1e-6
            )

    def test_run_forward_input_validation(self, tiny_llama: LlamaForCausalLM) -> None:
        with pytest.raises(ValueError, match="shape"):
            run_forward(tiny_llama, torch.tensor([[1, 2], [3, 4]]))
        tiny_llama.train()
        try:
            with pytest.raises(RuntimeError, match="eval mode"):
                run_forward(tiny_llama, torch.tensor([[1, 2]]))
        finally:
            tiny_llama.eval()


class TestAgreementChecks:
    def test_baseline_control_catches_incorrect_hook(
        self, tiny_llama: LlamaForCausalLM
    ) -> None:
        ids = torch.tensor([[3, 1, 4, 1, 5, 9]])
        base = run_forward(tiny_llama, ids)
        module = tiny_llama.model.layers[1].self_attn.o_proj

        # A deliberately wrong "no-op": reverses token order when restoring the output.
        handle = module.register_forward_hook(lambda _m, _i, o: o.flip(1))
        try:
            broken = run_forward(tiny_llama, ids)
        finally:
            handle.remove()
        assert not check_agreement([base], [broken], atol=0.0)["passed"]

        iv = LinearIntervention(module, "control", module_name="o_proj")
        with iv.attached():
            good = run_forward(tiny_llama, ids)
        assert check_agreement([base], [good], atol=0.0)["passed"]
        assert len(module._forward_hooks) == 0

    def test_upstream_layers_are_untouched_by_intervention(
        self, tiny_llama: LlamaForCausalLM
    ) -> None:
        ids = torch.tensor([[3, 1, 4, 1, 5, 9]])
        base = run_forward(tiny_llama, ids)
        module = tiny_llama.model.layers[1].mlp.down_proj
        iv = LinearIntervention(module, "intervention", SMALL_CFG.config)
        with iv.attached():
            out = run_forward(tiny_llama, ids)
        for i in (0, 1):  # embeddings and layer_0 output precede layer 1
            np.testing.assert_array_equal(out.hidden_states[i], base.hidden_states[i])
        assert not np.array_equal(out.hidden_states[2], base.hidden_states[2])


class TestExperiment:
    def test_end_to_end_results_and_artifacts(
        self, tiny_llama: LlamaForCausalLM, tmp_path: Path
    ) -> None:
        spec = ExperimentSpec(
            layers=(0, 2),
            projections=("q_proj", "down_proj"),
            configs=(NEAR_EXACT, SMALL_CFG),
        )
        prompts = _prompts()
        run_forward(
            tiny_llama, torch.tensor([[1, 2]])
        )  # transformers installs its own hooks
        hooks_before = _hook_counts(tiny_llama)
        results = run_model_impact(tiny_llama, prompts, spec)

        assert results["determinism_check"]["passed"]
        assert all(
            c["passed"] and c["replay_bitwise_exact"] for c in results["control_checks"]
        )
        assert results["intervention_repeat_check"]["passed"]
        rows = results["interventions"]
        assert len(rows) == spec.num_interventions == 8
        assert all(r["status"] == "ok" for r in rows)
        total_tokens = sum(len(p.input_ids) for p in prompts)
        for r in rows:
            assert r["shape_m"] == total_tokens
            assert r["upstream_unchanged"]
            assert r["logits"]["num_positions"] == total_tokens
            assert len(r["hidden_state_propagation"]) == NUM_LAYERS + 1
            assert r["simulated_cost"]["num_matmuls"] == len(prompts)
            assert (
                r["simulated_cost"]["num_macs"]
                == total_tokens * r["shape_k"] * r["shape_n"]
            )

        by_label = {
            r["config_label"]: r
            for r in rows
            if r["module_name"].endswith("0.mlp.down_proj")
        }
        near, coarse = by_label[NEAR_EXACT.label], by_label[SMALL_CFG.label]
        assert near["projection_error"]["accumulation_error"]["rel_l2"] < 1e-12
        assert near["projection_error"]["input_quantization_error"]["rel_l2"] == 0.0
        assert near["projection_error"]["injected_perturbation"]["rel_l2"] < 1e-5
        assert coarse["projection_error"]["accumulation_error"]["rel_l2"] > 1e-4
        assert coarse["logits"]["logit_rel_l2"] > near["logits"]["logit_rel_l2"], (
            "BF16/BF16 should perturb the logits more than the near-exact injection"
        )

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
        exp_id = experiment_id(manifest)
        out = write_artifacts(results, manifest, tmp_path, exp_id, make_figures=True)
        for name in (
            "manifest.json",
            "summary.json",
            "projection_metrics.csv",
            "layer_propagation.csv",
            "logits_metrics.json",
            "report.md",
            "figures/projection_vs_logit_error.png",
            "figures/hidden_state_propagation.png",
        ):
            assert (out / name).is_file(), name
        summary = json.loads((out / "summary.json").read_text())
        assert summary["checks"]["all_controls_passed"]
        assert summary["interventions_ok"] == 8
        man = json.loads((out / "manifest.json").read_text())
        assert man["workload"]["prompt_text_stored"] is False
        assert "text" not in man["workload"]["prompts"][0]
        report = (out / "report.md").read_text()
        assert "Simulated cycles" in report and "Measured wall-clock" in report
        # The experiment leaves the model's hook state exactly as it found it.
        assert _hook_counts(tiny_llama) == hooks_before
        assert all(
            len(m._forward_hooks) == 0
            for m in tiny_llama.modules()
            if isinstance(m, torch.nn.Linear)
        )

    def test_control_failure_skips_interventions(
        self, tiny_llama: LlamaForCausalLM
    ) -> None:
        spec = ExperimentSpec((1,), ("v_proj",), (SMALL_CFG,), control_atol=0.0)
        module = tiny_llama.model.layers[1].self_attn.v_proj
        original_forward = module.forward
        calls = {"n": 0}

        def flaky_forward(x: torch.Tensor) -> torch.Tensor:
            # Deterministic for the two baseline passes, perturbed afterwards (during control).
            calls["n"] += 1
            y = original_forward(x)
            return y if calls["n"] <= 4 else y + 1e-3

        module.forward = flaky_forward  # type: ignore[method-assign]
        try:
            results = run_model_impact(tiny_llama, _prompts(), spec)
        finally:
            del module.forward
        assert not results["control_checks"][0]["passed"]
        row = results["interventions"][0]
        assert row["status"] == "skipped"
        assert "control" in row["skip_reason"]

    def test_spec_validation(self, tiny_llama: LlamaForCausalLM) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            ExperimentSpec((), ("q_proj",)).validate()
        with pytest.raises(ValueError, match="Unknown projection"):
            ExperimentSpec((0,), ("attn",)).validate()
        with pytest.raises(ValueError, match="Duplicate layers"):
            ExperimentSpec((0, 0), ("q_proj",)).validate()
        with pytest.raises(ValueError, match="max_interventions"):
            ExperimentSpec(tuple(range(30)), ("q_proj", "k_proj", "v_proj")).validate()
        with pytest.raises(ValueError, match="out of range"):
            ExperimentSpec((5,), ("q_proj",)).validate(num_layers=3)
        bad = NamedConfig("bad", SystolicConfig(4, 4, quantize_inputs=False), "")
        with pytest.raises(ValueError, match="quantize_inputs"):
            ExperimentSpec((0,), ("q_proj",), (bad,)).validate()
        bad_acc = NamedConfig("bad", SystolicConfig(4, 4, acc_dtype="fp8_e4m3"), "")
        with pytest.raises(ValueError, match="accumulator"):
            ExperimentSpec((0,), ("q_proj",), (bad_acc,)).validate()
        with pytest.raises(ValueError, match="Duplicate config"):
            ExperimentSpec((0,), ("q_proj",), (SMALL_CFG, SMALL_CFG)).validate()
        with pytest.raises(ValueError, match="top_k"):
            ExperimentSpec((0,), ("q_proj",), top_k=0).validate()
        assert len({c.label for c in DEFAULT_CONFIGS}) == len(DEFAULT_CONFIGS)
        ExperimentSpec((0,), ("q_proj",)).validate()

    def test_prompt_loading(self, tmp_path: Path) -> None:
        good = tmp_path / "p.jsonl"
        good.write_text(
            '{"id": "x", "text": "hello"}\n\n{"id": "y", "text": "world"}\n'
        )
        assert load_prompts_jsonl(good) == [Prompt("x", "hello"), Prompt("y", "world")]
        dup = tmp_path / "dup.jsonl"
        dup.write_text('{"id": "x", "text": "a"}\n{"id": "x", "text": "b"}\n')
        with pytest.raises(ValueError, match="duplicate"):
            load_prompts_jsonl(dup)
        bad = tmp_path / "bad.jsonl"
        bad.write_text('{"id": "x"}\n')
        with pytest.raises(ValueError, match="text"):
            load_prompts_jsonl(bad)


@pytest.mark.slow
@pytest.mark.skipif(
    os.environ.get("SYSTOLIC_DRIFT_RUN_SLOW") != "1",
    reason="set SYSTOLIC_DRIFT_RUN_SLOW=1 to run tests that load SmolLM2-135M",
)
def test_smollm2_single_intervention_smoke() -> None:
    from systolic_drift.experiment import tokenize_prompts
    from systolic_drift.runtime import load_hf_model

    model, tok = load_hf_model("HuggingFaceTB/SmolLM2-135M", None, "float32", "cpu")
    prompts = tokenize_prompts(
        tok, [Prompt("p0", "The capital of France is")], max_seq_len=8
    )
    cfg = NamedConfig(
        "bf16_bf16_ws16",
        SystolicConfig(16, 16, input_dtype="bf16", acc_dtype="bf16"),
        "smoke",
    )
    results = run_model_impact(
        model, prompts, ExperimentSpec((15,), ("v_proj",), (cfg,))
    )
    assert results["determinism_check"]["passed"]
    assert results["control_checks"][0]["passed"]
    row = results["interventions"][0]
    assert row["status"] == "ok" and row["upstream_unchanged"]
    assert row["logits"]["logit_rel_l2"] > 0.0
