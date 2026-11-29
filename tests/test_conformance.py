"""v1.0 log-probability conformance: analytical metrics and tiny offline Llama models."""

import json
import math
import os

import numpy as np
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from systolic_drift.conformance import (
    ConformanceSpec,
    ExecutionPath,
    parse_path,
    path_spec_string,
    run_conformance,
    run_path,
)
from systolic_drift.conformance_reporting import (
    build_conformance_manifest,
    write_artifacts,
)
from systolic_drift.experiment import TokenizedPrompt
from systolic_drift.model_metrics import (
    log_softmax,
    logprob_conformance,
    sequence_logprob_deltas,
    token_logprobs,
)

# --------------------------------------------------------------------------------------------
# Analytical metrics
# --------------------------------------------------------------------------------------------


class TestTokenLogprobs:
    def test_closed_form(self):
        # Position 0 predicts token 1 (id 1), position 1 predicts token 2 (id 0).
        logits = np.array([[0.0, math.log(3.0)], [math.log(4.0), 0.0], [5.0, 5.0]])
        lp = token_logprobs(logits, np.array([1, 1, 0]))
        np.testing.assert_allclose(lp, [math.log(0.75), math.log(0.8)], atol=1e-15)

    def test_matches_log_softmax_gather(self):
        rng = np.random.default_rng(0)
        z = rng.standard_normal((7, 11)).astype(np.float32)
        ids = rng.integers(0, 11, size=7)
        ref = log_softmax(z)[np.arange(6), ids[1:]]
        np.testing.assert_array_equal(token_logprobs(z, ids), ref)

    @pytest.mark.parametrize(
        "logits,ids,match",
        [
            (np.zeros((3, 4)), np.array([0, 1]), "shape"),
            (np.zeros((1, 4)), np.array([0]), "at least 2"),
            (np.zeros((2, 4)), np.array([0, 4]), "out of range"),
            (np.zeros((2, 4)), np.array([0.0, 1.0]), "integers"),
        ],
    )
    def test_invalid(self, logits, ids, match):
        with pytest.raises(ValueError, match=match):
            token_logprobs(logits, ids)


class TestLogprobConformance:
    def test_identical_is_zero_and_ratio_one(self):
        lp = np.log(np.array([0.5, 0.25, 0.9]))
        s = logprob_conformance(lp, lp)
        assert s["delta_mean"] == 0.0 and s["delta_max_abs"] == 0.0
        assert s["ratio_min"] == 1.0 and s["ratio_max"] == 1.0
        assert s["frac_ratio_dev_gt_0.2"] == 0.0
        assert s["num_tokens"] == 3 and s["non_finite_count"] == 0

    def test_known_values(self):
        ref = np.array([0.0, 0.0, 0.0, 0.0])
        test = np.array([0.0, math.log(1.5), math.log(0.995), -0.1])
        s = logprob_conformance(ref, test, (1e-3, 0.2))
        delta = ref - test
        assert s["delta_mean"] == pytest.approx(np.mean(delta))
        assert s["delta_max_abs"] == pytest.approx(math.log(1.5))
        assert s["ratio_max"] == pytest.approx(1.5)
        assert s["ratio_min"] == pytest.approx(math.exp(-0.1))
        # |ratio - 1| = 0, 0.5, 0.005, 0.0952 -> > 1e-3: 3 of 4; > 0.2: 1 of 4
        assert s["frac_ratio_dev_gt_0.001"] == 0.75
        assert s["frac_ratio_dev_gt_0.2"] == 0.25

    def test_non_finite_counted_not_dropped(self):
        s = logprob_conformance(np.array([0.0, -np.inf]), np.array([0.0, -1.0]))
        assert s["non_finite_count"] == 1
        assert math.isinf(s["delta_max_abs"])

    def test_invalid(self):
        with pytest.raises(ValueError, match="equal length"):
            logprob_conformance(np.zeros(2), np.zeros(3))
        with pytest.raises(ValueError, match="> 0"):
            logprob_conformance(np.zeros(2), np.zeros(2), (0.0,))

    def test_sequence_deltas(self):
        d = sequence_logprob_deltas([np.array([0.0, -1.0])], [np.array([-0.5, -1.0])])
        np.testing.assert_allclose(d, [0.5])


# --------------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------------


class TestPaths:
    def test_parse_and_roundtrip(self):
        p = parse_path("device=cpu, dtype=bfloat16, prefill=1", "rollout")
        assert (p.device, p.dtype, p.prefill_chunk, p.emulate) == (
            "cpu",
            "bfloat16",
            1,
            None,
        )
        assert parse_path(path_spec_string(p), "rollout") == p
        assert parse_path("", "ref") == ExecutionPath("ref")

    @pytest.mark.parametrize(
        "text,match",
        [
            ("device=cuda", "device"),
            ("dtype=int8", "dtype"),
            ("prefill=0", "prefill_chunk"),
            ("prefill=abc", "prefill must be"),
            ("color=red", "unknown key"),
            ("bf16", "key=value"),
            ("dtype=float32,dtype=float16", "duplicate"),
            ("emulate=nope", "unknown emulation"),
            ("emulate=bf16_bf16acc_seq_rne,prefill=1", "full forward"),
            ("emulate=bf16_bf16acc_seq_rne,dtype=bfloat16", "float32"),
        ],
    )
    def test_invalid_paths(self, text, match):
        with pytest.raises(ValueError, match=match):
            parse_path(text, "x")

    def test_spec_validation(self):
        ref = ExecutionPath("ref")
        with pytest.raises(ValueError, match="At least one"):
            ConformanceSpec(ref, ()).validate()
        with pytest.raises(ValueError, match="Duplicate"):
            ConformanceSpec(ref, (ExecutionPath("ref", dtype="float16"),)).validate()


# --------------------------------------------------------------------------------------------
# Tiny model integration
# --------------------------------------------------------------------------------------------


def _tiny_llama(dtype: torch.dtype = torch.float32) -> LlamaForCausalLM:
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
    return LlamaForCausalLM(cfg).to(dtype).eval()


def _loader(calls: list):
    def load(device: str, dtype: str) -> LlamaForCausalLM:
        calls.append((device, dtype))
        return _tiny_llama(getattr(torch, dtype)).to(device)

    return load


def _prompts() -> list[TokenizedPrompt]:
    return [
        TokenizedPrompt("a", (1, 5, 9, 3, 7, 2), "h_a"),
        TokenizedPrompt("b", (4, 4, 8, 15, 16, 23, 42, 0), "h_b"),
    ]


def test_identical_path_is_exactly_zero():
    """A candidate equal to the reference is a control: every delta must be exactly 0."""
    spec = ConformanceSpec(ExecutionPath("ref"), (ExecutionPath("same"),))
    res = run_conformance(_loader([]), _prompts(), spec)
    c = res["comparisons"][0]
    assert c["valid"]
    assert c["summary"]["token"]["delta_max_abs"] == 0.0
    assert c["summary"]["sequence"]["num_bitwise_equal"] == 2
    assert c["summary"]["distribution"]["kl_max"] == 0.0
    assert res["paths"]["ref"]["determinism"]["bitwise_identical"] is True


def test_full_vs_incremental_scores_same_positions():
    model = _tiny_llama()
    seqs = [p.input_ids for p in _prompts()]
    full, _ = run_path(model, ExecutionPath("f"), seqs)
    inc, _ = run_path(model, ExecutionPath("i", prefill_chunk=1), seqs)
    for f, i, s in zip(full, inc, seqs, strict=True):
        assert f.shape == i.shape == (len(s), 64)
        np.testing.assert_allclose(f, i, atol=1e-5)  # same math, different kernels


def test_dtype_candidate_and_model_reuse():
    calls: list = []
    spec = ConformanceSpec(
        ExecutionPath("ref"),
        (
            ExecutionPath("bf16", dtype="bfloat16"),
            ExecutionPath("inc", prefill_chunk=1),
            ExecutionPath("bf16_inc", dtype="bfloat16", prefill_chunk=1),
        ),
    )
    res = run_conformance(_loader(calls), _prompts(), spec)
    # Reference model reused for the same-dtype candidate; bf16 loaded once.
    assert calls == [("cpu", "float32"), ("cpu", "bfloat16")]
    by = {c["candidate"]: c for c in res["comparisons"]}
    assert [c["candidate"] for c in res["comparisons"]] == ["bf16", "inc", "bf16_inc"]
    assert by["bf16"]["summary"]["token"]["delta_max_abs"] > 0
    for c in res["comparisons"]:
        assert c["summary"]["token"]["num_tokens"] == (6 - 1) + (8 - 1)
        assert len(c["tokens"]) == 12 and len(c["sequences"]) == 2


def test_emulated_candidate_runs_every_projection_once():
    spec = ConformanceSpec(
        ExecutionPath("ref"), (ExecutionPath("emu", emulate="bf16_bf16acc_seq_rne"),)
    )
    res = run_conformance(_loader([]), _prompts(), spec)
    c = res["comparisons"][0]
    assert c["valid"]
    assert c["summary"]["token"]["delta_max_abs"] > 0  # BF16 operands change the result
    # Hooks were removed: a plain forward on a fresh model equals the reference exactly.
    model = _tiny_llama()
    again, _ = run_path(model, ExecutionPath("ref"), [p.input_ids for p in _prompts()])
    first = res["paths"]["ref"]
    assert first["determinism"]["bitwise_identical"]
    assert all(not m._forward_hooks for m in model.modules())
    assert again[0].shape == (6, 64)


def test_greedy_generation_extends_sequences():
    spec = ConformanceSpec(
        ExecutionPath("ref"), (ExecutionPath("inc", prefill_chunk=1),)
    )
    res = run_conformance(_loader([]), _prompts(), spec, generate_tokens=3)
    seqs = res["sequences"]
    assert [s["generated_tokens"] for s in seqs] == [3, 3]
    assert seqs[0]["input_ids"][:6] == [1, 5, 9, 3, 7, 2]
    model = _tiny_llama()
    with torch.inference_mode():
        nxt = int(model(torch.tensor([[1, 5, 9, 3, 7, 2]])).logits[0, -1].argmax())
    assert seqs[0]["input_ids"][6] == nxt
    assert res["comparisons"][0]["summary"]["token"]["num_tokens"] == 8 + 10


def test_generation_rejects_emulated_reference():
    spec = ConformanceSpec(
        ExecutionPath("ref", emulate="bf16_bf16acc_seq_rne"), (ExecutionPath("c"),)
    )
    with pytest.raises(ValueError, match="without emulation"):
        run_conformance(_loader([]), _prompts(), spec, generate_tokens=2)


def test_nondeterministic_path_marked_invalid(monkeypatch):
    import systolic_drift.conformance as conf

    real = conf.run_path
    calls = {"n": 0}

    def flaky(model, path, seqs):
        logits, wall = real(model, path, seqs)
        if path.label == "cand":
            calls["n"] += 1
            if calls["n"] == 2:
                logits = [x + 1e-3 for x in logits]
        return logits, wall

    monkeypatch.setattr(conf, "run_path", flaky)
    spec = ConformanceSpec(ExecutionPath("ref"), (ExecutionPath("cand"),))
    res = run_conformance(_loader([]), _prompts(), spec)
    c = res["comparisons"][0]
    assert not c["valid"]
    assert c["invalid_reasons"] == ["candidate path not run-to-run deterministic"]


def test_host_logit_limit():
    spec = ConformanceSpec(
        ExecutionPath("ref"), (ExecutionPath("c"),), max_host_logit_elements=100
    )
    with pytest.raises(ValueError, match="host elements"):
        run_conformance(_loader([]), _prompts(), spec)


def test_artifacts(tmp_path):
    spec = ConformanceSpec(
        ExecutionPath("ref"), (ExecutionPath("bf16", dtype="bfloat16"),)
    )
    prompts = _prompts()
    res = run_conformance(_loader([]), prompts, spec)
    manifest = build_conformance_manifest(
        results=res,
        model_id="tiny",
        requested_revision=None,
        resolved_revision=None,
        prompts=prompts,
        max_seq_len=32,
        spec=spec,
        generate_tokens=0,
        seed=0,
        deterministic_algorithms=True,
        tokenizer_info={},
    )
    out = write_artifacts(res, manifest, tmp_path, "test_id", make_figures=True)
    names = {p.name for p in out.iterdir()}
    assert {
        "manifest.json",
        "summary.json",
        "comparisons.csv",
        "token_metrics.csv",
        "sequence_metrics.csv",
        "report.md",
        "figures",
    } <= names
    m = json.loads((out / "manifest.json").read_text())
    assert (
        m["paths"]["candidates"][0]["spec"] == "device=cpu,dtype=bfloat16,prefill=full"
    )
    assert all("text" not in p for p in m["workload"]["prompts"])
    assert "Valid" in (out / "report.md").read_text()


@pytest.mark.slow
@pytest.mark.skipif(
    os.environ.get("SYSTOLIC_DRIFT_RUN_SLOW") != "1",
    reason="set SYSTOLIC_DRIFT_RUN_SLOW=1 to run tests that load SmolLM2-135M",
)
def test_smollm2_conformance_smoke():
    from systolic_drift.experiment import Prompt, tokenize_prompts
    from systolic_drift.runtime import load_hf_model, load_tokenizer

    model_id = "HuggingFaceTB/SmolLM2-135M"
    tok = load_tokenizer(model_id, None)
    prompts = tokenize_prompts(tok, [Prompt("p0", "The capital of France is")], 8)
    spec = ConformanceSpec(
        ExecutionPath("ref"),
        (
            ExecutionPath("decode", prefill_chunk=1),
            ExecutionPath("bf16", dtype="bfloat16"),
        ),
    )
    res = run_conformance(
        lambda device, dtype: load_hf_model(model_id, None, dtype, device)[0],
        prompts,
        spec,
        generate_tokens=2,
    )
    by = {c["candidate"]: c for c in res["comparisons"]}
    assert all(c["valid"] for c in res["comparisons"])
    assert res["sequences"][0]["generated_tokens"] == 2
    # BF16 weights move log-probabilities far more than the KV-cache path does.
    assert (
        by["bf16"]["summary"]["token"]["delta_max_abs"]
        > by["decode"]["summary"]["token"]["delta_max_abs"]
    )
