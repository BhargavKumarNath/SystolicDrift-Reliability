"""Batched/chunked execution and op tracing on tiny randomly initialised local Llama models."""

import numpy as np
import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel, LlamaConfig, LlamaForCausalLM

from systolic_drift.batching import (
    PackedBatch,
    cache_keyword,
    pack_batch,
    row_invariance_probe,
    run_chunked_prefill,
    run_packed,
)
from systolic_drift.invariance import (
    attribute_ops,
    bitwise_equal,
    summarize_attribution,
)
from systolic_drift.runtime import UnsupportedModelError, run_forward
from systolic_drift.tracing import LlamaOpTracer, RowSelection, llama_op_graph

NUM_LAYERS = 3
SEQ_A = (1, 5, 9, 3, 7, 2)
SEQ_B = (4, 4, 8, 15, 16, 23, 42, 0, 11)
ATOL = 2e-5  # tiny FP32 model: padded/chunked kernels may round differently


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


def _alone(model: torch.nn.Module, seq: tuple[int, ...]) -> np.ndarray:
    return run_forward(model, torch.tensor([seq])).logits


def _hook_counts(model: torch.nn.Module) -> dict[str, tuple[int, int]]:
    return {
        n: (len(m._forward_hooks), len(m._forward_pre_hooks))
        for n, m in model.named_modules()
    }


class TestPackBatch:
    def test_right_padding_layout(self) -> None:
        p = pack_batch([SEQ_A, SEQ_B], padding_side="right", pad_token_id=63)
        assert p.batch_size == 2 and p.padded_len == len(SEQ_B) and p.has_padding
        assert p.spans == ((0, 6), (0, 9))
        assert p.input_ids[0].tolist() == [*SEQ_A, 63, 63, 63]
        assert p.attention_mask is not None
        assert p.attention_mask[0].tolist() == [1] * 6 + [0] * 3
        assert p.position_ids[0, :6].tolist() == list(range(6))
        assert p.position_ids[1].tolist() == list(range(9))

    def test_left_padding_positions_start_at_zero_for_real_tokens(self) -> None:
        p = pack_batch([SEQ_A, SEQ_B], padding_side="left")
        assert p.spans == ((3, 9), (0, 9))
        assert p.input_ids[0, 3:].tolist() == list(SEQ_A)
        assert p.position_ids[0].tolist() == [0, 0, 0, 0, 1, 2, 3, 4, 5]
        assert p.attention_mask is not None
        assert p.attention_mask[0].tolist() == [0] * 3 + [1] * 6

    def test_no_mask_without_padding_unless_explicit(self) -> None:
        assert pack_batch([SEQ_A, SEQ_A[::-1]]).attention_mask is None
        assert not pack_batch([SEQ_A]).has_padding
        p = pack_batch([SEQ_A], explicit_mask=True)
        assert p.attention_mask is not None and p.attention_mask.sum() == len(SEQ_A)
        assert pack_batch([SEQ_A], pad_to=8).attention_mask is not None

    def test_invalid_inputs(self) -> None:
        with pytest.raises(ValueError, match="At least one"):
            pack_batch([])
        with pytest.raises(ValueError, match="padding_side"):
            pack_batch([SEQ_A], padding_side="middle")
        with pytest.raises(ValueError, match="at least one token"):
            pack_batch([SEQ_A, ()])
        with pytest.raises(ValueError, match="pad_to"):
            pack_batch([SEQ_B], pad_to=3)
        with pytest.raises(TypeError, match="pad_token_id"):
            pack_batch([SEQ_A], pad_token_id=1.5)  # type: ignore[arg-type]


class TestPackedExecution:
    def test_batch_of_one_matches_v02_forward_bitwise(
        self, tiny_llama: LlamaForCausalLM
    ) -> None:
        out = run_packed(tiny_llama, pack_batch([SEQ_A]))
        assert bitwise_equal(out.logits[0], _alone(tiny_llama, SEQ_A))

    @pytest.mark.parametrize("side", ["right", "left"])
    def test_padded_batch_preserves_each_request(
        self, tiny_llama: LlamaForCausalLM, side: str
    ) -> None:
        ref_a, ref_b = _alone(tiny_llama, SEQ_A), _alone(tiny_llama, SEQ_B)
        for order in ((SEQ_A, SEQ_B), (SEQ_B, SEQ_A)):
            out = run_packed(
                tiny_llama, pack_batch(list(order), padding_side=side, pad_to=12)
            )
            got = dict(zip((len(s) for s in order), out.logits, strict=True))
            assert got[6].shape == ref_a.shape and got[9].shape == ref_b.shape
            np.testing.assert_allclose(got[6], ref_a, atol=ATOL, rtol=0)
            np.testing.assert_allclose(got[9], ref_b, atol=ATOL, rtol=0)

    def test_rows_are_not_swapped(self, tiny_llama: LlamaForCausalLM) -> None:
        seq_c = (60, 61, 62, 59, 58, 57)  # same length as SEQ_A, different tokens
        out = run_packed(tiny_llama, pack_batch([seq_c, SEQ_A]))
        assert np.max(np.abs(out.logits[0] - _alone(tiny_llama, SEQ_A))) > 1e-3
        np.testing.assert_allclose(
            out.logits[1], _alone(tiny_llama, SEQ_A), atol=ATOL, rtol=0
        )

    @pytest.mark.parametrize("side", ["right", "left"])
    def test_pad_token_content_does_not_reach_real_tokens(
        self, tiny_llama: LlamaForCausalLM, side: str
    ) -> None:
        a = run_packed(tiny_llama, pack_batch([SEQ_A], padding_side=side, pad_to=10))
        b = run_packed(
            tiny_llama,
            pack_batch([SEQ_A], padding_side=side, pad_to=10, pad_token_id=63),
        )
        assert bitwise_equal(a.logits[0], b.logits[0])

    def test_requires_eval_mode(self, tiny_llama: LlamaForCausalLM) -> None:
        tiny_llama.train()
        try:
            with pytest.raises(RuntimeError, match="eval mode"):
                run_packed(tiny_llama, pack_batch([SEQ_A]))
            with pytest.raises(RuntimeError, match="eval mode"):
                run_chunked_prefill(tiny_llama, SEQ_A, 2)
        finally:
            tiny_llama.eval()


class TestChunkedPrefill:
    @pytest.mark.parametrize("chunk", [1, 2, 4, 9, 50])
    def test_matches_full_forward(
        self, tiny_llama: LlamaForCausalLM, chunk: int
    ) -> None:
        out = run_chunked_prefill(tiny_llama, SEQ_B, chunk)
        ref = _alone(tiny_llama, SEQ_B)
        assert out.logits[0].shape == ref.shape
        np.testing.assert_allclose(out.logits[0], ref, atol=ATOL, rtol=0)

    def test_ignored_cache_is_detected(self, tiny_llama: LlamaForCausalLM) -> None:
        """A model that drops the cache argument must fail loudly, never return logits."""

        class DropsCache(torch.nn.Module):
            def __init__(self, inner: LlamaForCausalLM) -> None:
                super().__init__()
                self.inner = inner
                self.config = inner.config
                self.training = False

            def forward(self, input_ids, position_ids, use_cache, cache=None):
                return self.inner(input_ids=input_ids, position_ids=position_ids)

        with pytest.raises(RuntimeError, match="KV cache holds 0 tokens"):
            run_chunked_prefill(DropsCache(tiny_llama), SEQ_A, 2)

    def test_cache_keyword_follows_signature(
        self, tiny_llama: LlamaForCausalLM
    ) -> None:
        import inspect

        params = inspect.signature(tiny_llama.forward).parameters
        expected = "cache" if "cache" in params else "past_key_values"
        assert cache_keyword(tiny_llama) == expected
        with pytest.raises(TypeError, match="neither"):
            cache_keyword(torch.nn.Linear(2, 2))

    def test_invalid_chunk(self, tiny_llama: LlamaForCausalLM) -> None:
        for bad in (0, -1, 1.5, True):
            with pytest.raises(ValueError, match="chunk_size"):
                run_chunked_prefill(tiny_llama, SEQ_A, bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="at least one token"):
            run_chunked_prefill(tiny_llama, (), 2)


def _trace(
    model: torch.nn.Module, packed: PackedBatch, slot: int
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    start, stop = packed.spans[slot]
    tracer = LlamaOpTracer(model, RowSelection(slot, start, stop))
    with tracer.attached():
        out = run_packed(model, packed)
    return tracer.tensors(1), out.logits[slot]


class TestTracer:
    def test_trace_covers_graph_and_is_read_only(
        self, tiny_llama: LlamaForCausalLM
    ) -> None:
        before = _hook_counts(tiny_llama)
        packed = pack_batch([SEQ_A, SEQ_B], padding_side="left")
        untraced = run_packed(tiny_llama, packed).logits[0]
        trace, traced = _trace(tiny_llama, packed, 0)
        assert _hook_counts(tiny_llama) == before
        assert bitwise_equal(traced, untraced)
        graph = llama_op_graph(NUM_LAYERS)
        keys = {k for op in graph for k in (*op.inputs, *op.outputs)}
        assert keys == set(trace)
        assert trace["L0.q_proj.in"].shape == (len(SEQ_A), 16)
        assert trace["rotary.pos"].tolist() == list(range(len(SEQ_A)))
        assert bitwise_equal(trace["lm_head.out"], traced)
        # Captured identities: q_proj consumes exactly what input_layernorm produced.
        assert bitwise_equal(trace["L1.q_proj.in"], trace["L1.input_layernorm.out"])

    def test_chunked_trace_concatenates_calls(
        self, tiny_llama: LlamaForCausalLM
    ) -> None:
        tracer = LlamaOpTracer(tiny_llama, RowSelection(0))
        with tracer.attached():
            out = run_chunked_prefill(tiny_llama, SEQ_B, 4)
        trace = tracer.tensors(3)
        assert trace["L2.down_proj.out"].shape == (len(SEQ_B), 16)
        assert bitwise_equal(trace["lm_head.out"], out.logits[0])
        with pytest.raises(RuntimeError, match="expected 1"):
            tracer.tensors(1)

    def test_identical_contexts_are_invariant(
        self, tiny_llama: LlamaForCausalLM
    ) -> None:
        packed = pack_batch([SEQ_A])
        a, _ = _trace(tiny_llama, packed, 0)
        b, _ = _trace(tiny_llama, packed, 0)
        res = attribute_ops(llama_op_graph(NUM_LAYERS), a, b)
        assert {r.classification for r in res} == {"invariant"}
        assert summarize_attribution(res)["first_source_op"] is None

    def test_unsupported_architecture_rejected(self) -> None:
        gpt2 = GPT2LMHeadModel(
            GPT2Config(n_layer=1, n_embd=8, n_head=2, vocab_size=32)
        ).eval()
        with pytest.raises(UnsupportedModelError):
            LlamaOpTracer(gpt2, RowSelection(0))

    def test_graph_validation(self) -> None:
        with pytest.raises(ValueError, match="num_layers"):
            llama_op_graph(0)


class _ToggledSiLU(torch.nn.Module):
    """SiLU that adds 1e-3 when ``on``: a planted context-dependent elementwise op."""

    def __init__(self) -> None:
        super().__init__()
        self.on = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.silu(x) + (1e-3 if self.on else 0.0)


class TestAttributionFindsPlantedSource:
    """Both traces execute the *same* context; only a planted toggle differs between them, so
    the tests check attribution logic independently of whether the backend's own kernels are
    batch-invariant (they are not on every platform, see test_batch_invariance)."""

    def _model(self, tiny_llama: LlamaForCausalLM) -> LlamaForCausalLM:
        model = LlamaForCausalLM(tiny_llama.config).eval()
        model.load_state_dict(tiny_llama.state_dict())
        return model

    def test_planted_projection_source(self, tiny_llama: LlamaForCausalLM) -> None:
        model = self._model(tiny_llama)
        state = {"on": False}
        up = model.model.layers[1].mlp.up_proj
        handle = up.register_forward_hook(
            lambda _m, _i, o: o + (1e-3 if state["on"] else 0.0)
        )
        packed = pack_batch([SEQ_A, SEQ_B], padding_side="left")
        try:
            ref, _ = _trace(model, packed, 0)
            state["on"] = True
            test, _ = _trace(model, packed, 0)
        finally:
            handle.remove()
        res = attribute_ops(llama_op_graph(NUM_LAYERS), ref, test)
        s = summarize_attribution(res)
        assert s["sources"] == ["L1.up_proj"]
        assert s["first_affected_layer"] == 1
        by_name = {r.name: r.classification for r in res}
        assert by_name["L0.down_proj"] == "invariant"
        assert by_name["L1.mlp_act"] == "propagated"
        assert by_name["lm_head"] == "propagated"

    def test_planted_elementwise_pseudo_op(self, tiny_llama: LlamaForCausalLM) -> None:
        model = self._model(tiny_llama)
        act = _ToggledSiLU()
        model.model.layers[2].mlp.act_fn = act
        packed = pack_batch([SEQ_A])
        ref, _ = _trace(model, packed, 0)
        act.on = True
        test, _ = _trace(model, packed, 0)
        res = attribute_ops(llama_op_graph(NUM_LAYERS), ref, test)
        assert summarize_attribution(res)["sources"] == ["L2.mlp_act"]
        by_name = {r.name: r.classification for r in res}
        assert by_name["L2.gate_proj"] == "invariant"
        assert by_name["L2.down_proj"] in ("propagated", "absorbed")


class _RowCountDependentLinear(torch.nn.Linear):
    """Planted row-count dependence: adds 1e-3 when called with more than 4 rows."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x) + (1e-3 if x.shape[-2] > 4 else 0.0)


class _LastRowDependentNorm(torch.nn.Module):
    """Planted dependence visible only beyond the first row: single-row calls shift by 1e-3
    unless they carry the request's first row (detected by value)."""

    def __init__(self, first: torch.Tensor) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(first.shape[-1]))
        self.first = first

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        single_non_first = x.shape[-2] == 1 and not torch.equal(x[0, 0], self.first)
        return x * self.weight + (1e-3 if single_non_first else 0.0)


class TestRowInvarianceProbe:
    def test_structure_and_tiling(self) -> None:
        torch.manual_seed(0)
        lin = torch.nn.Linear(8, 5)
        rows = np.random.default_rng(0).normal(size=(6, 8)).astype(np.float32)
        res = row_invariance_probe(lin, rows, [12, 1, 6, 3, 6])
        assert [r["rows"] for r in res] == [1, 3, 6, 12]
        assert [r["rows_compared"] for r in res] == [6, 6, 6, 6]
        full = next(r for r in res if r["rows"] == 6)
        assert full["bitwise_equal"] and full["max_abs_diff"] == 0.0

    def test_detects_planted_row_count_dependence(self) -> None:
        torch.manual_seed(0)
        lin = _RowCountDependentLinear(8, 5)
        rows = np.random.default_rng(1).normal(size=(6, 8)).astype(np.float32)
        res = {r["rows"]: r for r in row_invariance_probe(lin, rows, [2, 4, 6, 12])}
        assert not res[2]["bitwise_equal"] and not res[4]["bitwise_equal"]
        assert res[2]["rows_bitwise_equal"] == 0
        assert res[4]["max_abs_diff"] == pytest.approx(1e-3, rel=1e-3)
        assert res[6]["bitwise_equal"] and res[12]["bitwise_equal"]

    def test_all_rows_are_compared_below_request_length(self) -> None:
        """A prefix-only probe would miss this: row 0 is unaffected at M=1, rows 1.. are not."""
        rows = np.random.default_rng(2).normal(size=(6, 4)).astype(np.float32)
        mod = _LastRowDependentNorm(torch.from_numpy(rows[0]))
        res = {r["rows"]: r for r in row_invariance_probe(mod, rows, [1, 2, 4, 6])}
        assert not res[1]["bitwise_equal"] and res[1]["rows_bitwise_equal"] == 1
        assert res[2]["bitwise_equal"] and res[6]["bitwise_equal"]
        # M=4 leaves a 2-row remainder slice: still no single-row call, so still equal.
        assert res[4]["bitwise_equal"]

    def test_invalid_inputs(self) -> None:
        lin = torch.nn.Linear(4, 2)
        with pytest.raises(ValueError, match="rows"):
            row_invariance_probe(lin, np.zeros((0, 4), dtype=np.float32), [1])
        with pytest.raises(ValueError, match="row_counts"):
            row_invariance_probe(lin, np.zeros((2, 4), dtype=np.float32), [0])
