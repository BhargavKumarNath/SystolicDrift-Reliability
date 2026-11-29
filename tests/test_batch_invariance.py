"""v0.3 batch-invariance experiment on tiny local Llama models (+ optional SmolLM2 test)."""

import json
import os
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from systolic_drift.batch_invariance import (
    BatchInvarianceSpec,
    build_batch_manifest,
    build_contexts,
    build_requests,
    run_batch_invariance,
)
from systolic_drift.batch_reporting import write_artifacts
from systolic_drift.experiment import TokenizedPrompt, experiment_id

PROMPTS = [
    TokenizedPrompt("p0", (1, 5, 9, 3, 7, 2), "h0"),
    TokenizedPrompt("p1", (4, 4, 8, 15, 16, 23, 42, 0), "h1"),
    TokenizedPrompt("p2", (10, 11, 12, 13, 14), "h2"),
    TokenizedPrompt("p3", (30, 31, 2, 33, 34, 35, 36), "h3"),
]
SPEC = BatchInvarianceSpec(
    batch_sizes=(2, 4),
    order_batch_size=4,
    pad_extra=(3,),
    composition_batch_size=2,
    composition_sets=2,
    prefill_chunks=(2,),
    repeats=2,
)


@pytest.fixture(scope="module")
def tiny_llama() -> LlamaForCausalLM:
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=True,
    )
    return LlamaForCausalLM(cfg).eval()


@pytest.fixture(scope="module")
def results(tiny_llama: LlamaForCausalLM) -> dict:
    return run_batch_invariance(tiny_llama, PROMPTS, SPEC, pad_token_id=0)


class TestSpecAndContexts:
    def test_requests(self) -> None:
        natural, equal, t_eq = build_requests(PROMPTS, None)
        assert t_eq == 5
        assert [r.num_tokens for r in natural] == [6, 8, 5, 7]
        assert all(r.num_tokens == 5 for r in equal)
        assert (
            equal[1].request_id == "p1[:5]"
            and equal[1].input_ids == PROMPTS[1].input_ids[:5]
        )
        with pytest.raises(ValueError, match="exceeds the shortest"):
            build_requests(PROMPTS, 6)

    def test_context_layout(self) -> None:
        natural, equal, _ = build_requests(PROMPTS, None)
        ctx = {c.context_id: c for c in build_contexts(natural, equal, SPEC)}
        assert ctx["bs4"].members == ("p0[:5]", "p1[:5]", "p2[:5]", "p3[:5]")
        rev = ctx["order_rev4"]
        assert rev.members == tuple(reversed(ctx["bs4"].members))
        assert rev.matched_baseline == "bs4"
        comp = [c for c in ctx.values() if c.dimension == "composition"]
        assert {c.pad_to for c in comp} == {
            8
        }  # fixed padded length: only neighbours change
        assert all(c.compare_slots == (0,) for c in comp)
        assert ctx["comp2:p0:set1"].matched_baseline == "comp2:p0:set0"
        assert ctx["comp2:p0:set0"].members != ctx["comp2:p0:set1"].members
        assert ctx["pad_left+3:p1"].pad_to == 11
        assert "chunk2:p2" in ctx and ctx["cache_full:p2"].prefill_chunk == 5
        ids = list(ctx)
        for c in ctx.values():  # baselines precede their dependents
            if c.matched_baseline:
                assert ids.index(c.matched_baseline) < ids.index(c.context_id)

    @pytest.mark.parametrize(
        "change,match",
        [
            ({"repeats": 1}, "repeats"),
            ({"batch_sizes": (1, 2)}, "batch_sizes"),
            ({"batch_sizes": (2, 2)}, "duplicates"),
            ({"padding_sides": ("up",)}, "padding side"),
            ({"composition_padding_side": "up"}, "padding side"),
            ({"pad_extra": (0,)}, "pad_extra"),
            ({"prefill_chunks": (0,)}, "prefill_chunks"),
            ({"batch_sizes": (2, 8)}, "cannot fill a batch"),
            ({"max_contexts": 5}, "max_contexts"),
            ({"probe_modules": ("L0.attn",)}, "probe module"),
            ({"probe_row_counts": (0,)}, "probe_row_counts"),
        ],
    )
    def test_invalid_specs(self, change: dict, match: str) -> None:
        natural, equal, _ = build_requests(PROMPTS, None)
        with pytest.raises(ValueError, match=match):
            build_contexts(natural, equal, replace(SPEC, **change))

    def test_batch_token_limit(self, tiny_llama: LlamaForCausalLM) -> None:
        with pytest.raises(ValueError, match="max_batch_tokens"):
            run_batch_invariance(
                tiny_llama, PROMPTS, replace(SPEC, max_batch_tokens=10), pad_token_id=0
            )


class TestExperiment:
    def test_validity_checks(self, results: dict) -> None:
        assert all(c["run_to_run_bitwise"] for c in results["context_runs"])
        assert all(r["bitwise_equal"] for r in results["reference_revisit"])
        assert all(c["interpretable"] for c in results["comparisons"])
        assert results["attribution_status"]["trace_control_failures"] == 0
        assert results["attribution_status"]["skipped_over_limit"] == 0

    def test_comparison_coverage(self, results: dict) -> None:
        comps = results["comparisons"]
        dims = {c["dimension"] for c in comps}
        assert dims == {
            "batch_size",
            "order",
            "padding",
            "composition",
            "prefill_chunk",
        }
        bs4 = [c for c in comps if c["candidate_context"] == "bs4"]
        assert sorted(c["candidate_slot"] for c in bs4) == [0, 1, 2, 3]
        order = [c for c in comps if c["dimension"] == "order"]
        assert {c["comparison"] for c in order} == {"vs_reference", "vs_matched"}
        rev = {c["request_id"]: c["candidate_slot"] for c in order}
        assert rev["p0[:5]"] == 3 and rev["p3[:5]"] == 0
        comp = [c for c in comps if c["dimension"] == "composition"]
        assert all(c["candidate_slot"] == 0 for c in comp)
        assert len([c for c in comp if c["comparison"] == "vs_matched"]) == len(PROMPTS)
        for c in comps:
            assert c["num_positions"] == c["num_tokens"]

    def test_every_difference_is_attributed(self, results: dict) -> None:
        differing = {
            c["comparison_id"] for c in results["comparisons"] if not c["bitwise_equal"]
        }
        attributed = {a["comparison_id"] for a in results["attributions"]}
        assert attributed == differing
        for a in results["attributions"]:
            assert a["trace_control_passed"]
            assert len(a["residual_max_abs_by_layer"]) == 3

    def test_kernel_probe(self, results: dict) -> None:
        probe = results["kernel_probe"]
        mods = {p["module"] for p in probe}
        assert mods == {
            "L0.input_layernorm",
            "L0.q_proj",
            "L0.k_proj",
            "L0.down_proj",
            "lm_head",
        }
        for p in probe:
            assert p["request_id"] == "p0" and p["reference_rows"] == 6
            if p["rows"] == 6:  # same row count as the reference: must be bitwise equal
                assert p["bitwise_equal"]

    def test_context_records(self, results: dict) -> None:
        runs = {c["context_id"]: c for c in results["context_runs"]}
        assert runs["bs2"]["attention_mask_passed"] is False
        assert runs["mask:p0"]["attention_mask_passed"] is True
        assert runs["pad_right+3:p0"]["padded_tokens"] == 3
        assert (
            runs["chunk2:p1"]["num_forward_calls"] == 4
            and runs["chunk2:p1"]["use_cache"]
        )
        assert len(runs["bs4"]["logits_sha256"]) == 4

    def test_artifacts(
        self, tiny_llama: LlamaForCausalLM, results: dict, tmp_path: Path
    ) -> None:
        manifest = build_batch_manifest(
            model=tiny_llama,
            model_id="tiny-llama",
            requested_revision=None,
            resolved_revision=None,
            model_dtype="float32",
            device="cpu",
            prompts=PROMPTS,
            max_seq_len=32,
            spec=SPEC,
            pad_token_id=0,
            equal_len=results["equal_len"],
            seed=0,
            deterministic_algorithms=False,
            tokenizer_info={},
        )
        assert manifest["workload"]["prompt_text_stored"] is False
        out = write_artifacts(
            results, manifest, tmp_path, experiment_id(manifest), True
        )
        for name in (
            "manifest.json", "summary.json", "contexts.csv", "comparisons.csv",
            "attribution.json", "logits_metrics.json", "report.md",
            "figures/logit_deviation_by_context.png",
        ):  # fmt: skip
            assert (out / name).is_file(), name
        summary = json.loads((out / "summary.json").read_text())
        assert all(summary["checks"].values())
        assert set(summary["per_dimension"]) == {
            "batch_size", "order", "padding", "composition", "prefill_chunk"
        }  # fmt: skip
        report = (out / "report.md").read_text()
        for section in ("Validity checks", "Invariance by dimension", "Operation attribution",
                        "Measured wall-clock time", "Limitations", "Reproduction"):  # fmt: skip
            assert section in report
        assert "simulated cycles" in report


def test_planted_batch_variance_is_found_and_localised(
    tiny_llama: LlamaForCausalLM,
) -> None:
    """End to end: an operation whose output depends on batch size must make every batched
    comparison non-equal and be named as the first source, while batch-size-1 contexts that
    differ only in padding are unaffected by the planted effect.

    The plant sits on the first operation in execution order (layer-0 input RMSNorm) because
    the tiny FP32 model is itself not batch-invariant on every backend: on macOS/Accelerate its
    ``L0.q_proj`` GEMM already returns different bits for M=5 and M=10 rows. A plant further
    downstream would then be (correctly) classified as ``propagated``, not as the source."""
    model = LlamaForCausalLM(tiny_llama.config).eval()
    model.load_state_dict(tiny_llama.state_dict())
    norm = model.model.layers[0].input_layernorm
    handle = norm.register_forward_hook(lambda _m, _i, o: o + 1e-2 * (o.shape[0] - 1))
    try:
        res = run_batch_invariance(model, PROMPTS, SPEC, pad_token_id=0)
    finally:
        handle.remove()
    by_id = {a["comparison_id"]: a for a in res["attributions"]}
    batched = [
        c for c in res["comparisons"]
        if c["dimension"] == "batch_size" and c["comparison"] == "vs_reference"
    ]  # fmt: skip
    assert batched and not any(c["bitwise_equal"] for c in batched)
    for c in batched:
        a = by_id[c["comparison_id"]]
        # Its input (the embedding lookup) is exact, so the plant is always a "source". It is
        # the first source unless the backend's RoPE cos/sin also vary with tensor length.
        assert "L0.input_layernorm" in a["sources"]
        assert a["first_affected_layer"] == 0
    for a in res["attributions"]:
        if a["dimension"] in ("padding", "prefill_chunk"):
            assert "L0.input_layernorm" not in a["sources"]


@pytest.mark.slow
@pytest.mark.skipif(
    os.environ.get("SYSTOLIC_DRIFT_RUN_SLOW") != "1",
    reason="loads SmolLM2-135M; set SYSTOLIC_DRIFT_RUN_SLOW=1",
)
def test_smollm2_batch_invariance_smoke() -> None:
    from systolic_drift.experiment import Prompt, tokenize_prompts
    from systolic_drift.runtime import load_hf_model

    model, tok = load_hf_model("HuggingFaceTB/SmolLM2-135M", None, "float32", "cpu")
    prompts = tokenize_prompts(
        tok,
        [Prompt("a", "The capital of France is"), Prompt("b", "def add(a, b):\n    return"),
         Prompt("c", "Water boils at"), Prompt("d", "Once upon a time")],
        max_seq_len=16,
    )  # fmt: skip
    spec = BatchInvarianceSpec(
        batch_sizes=(2, 4), pad_extra=(8,), composition_batch_size=2, composition_sets=2,
        prefill_chunks=(2,), repeats=2, max_attributions=8,
    )  # fmt: skip
    res = run_batch_invariance(model, prompts, spec, pad_token_id=0)
    assert all(c["run_to_run_bitwise"] for c in res["context_runs"])
    assert all(r["bitwise_equal"] for r in res["reference_revisit"])
    assert res["attribution_status"]["trace_control_failures"] == 0
    for c in res["comparisons"]:
        assert c["non_finite_count"] == 0
        assert (
            c["logit_max_abs_error"] < 1e-2
        )  # FP32 rounding-level, not a semantic change
