"""v0.5 mitigation experiment end to end on a tiny randomly initialised Llama."""

import csv
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from systolic_drift.experiment import NamedConfig, TokenizedPrompt
from systolic_drift.mitigation import (
    FAMILIES_BY_NAME,
    SELECTION_FIELDS,
    MitigationSpec,
    StrategyFamily,
    build_mitigation_manifest,
    rank_units,
    run_mitigation,
    split_holdout,
)
from systolic_drift.mitigation_reporting import write_artifacts
from systolic_drift.pareto import ErrorBudget, pareto_front
from systolic_drift.plans import decoder_units


@pytest.fixture(scope="module")
def tiny_llama() -> LlamaForCausalLM:
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=True,
    )
    return LlamaForCausalLM(cfg).eval()


CAL = [
    TokenizedPrompt("a", (1, 5, 9, 3, 7, 2), "h_a"),
    TokenizedPrompt("b", (4, 4, 8, 15, 16, 23, 42, 0), "h_b"),
]
HOLD = [
    TokenizedPrompt("c", (2, 7, 1, 8, 2, 8), "h_c"),
    TokenizedPrompt(
        "a_dup", (1, 5, 9), "h_a"
    ),  # same text hash as a calibration prompt
]


@pytest.fixture(scope="module")
def experiment(tiny_llama: LlamaForCausalLM, tmp_path_factory: pytest.TempPathFactory):  # type: ignore[no-untyped-def]
    scope = decoder_units(tiny_llama)
    spec = MitigationSpec(notes={"command": "pytest"})
    results = run_mitigation(tiny_llama, scope, CAL, HOLD, spec)
    kept, _ = split_holdout(CAL, HOLD)
    manifest = build_mitigation_manifest(
        model=tiny_llama,
        model_id="tiny-llama",
        requested_revision=None,
        resolved_revision=None,
        model_dtype="float32",
        device="cpu",
        calibration=CAL,
        holdout=kept,
        max_seq_len=32,
        scope=scope,
        total_units=len(scope),
        spec=spec,
        seed=0,
        deterministic_algorithms=False,
        tokenizer_info={},
    )
    out = write_artifacts(results, manifest, tmp_path_factory.mktemp("v05"), "test")
    return scope, spec, results, out


def _rows(path: Path) -> list[dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


class TestEndToEnd:
    def test_validity_checks(self, experiment) -> None:  # type: ignore[no-untyped-def]
        _, _, results, out = experiment
        summary = json.loads((out / "summary.json").read_text())
        assert all(summary["checks"].values()), summary["checks"]
        assert results["holdout_prompts_dropped_as_overlapping"] == ["a_dup"]
        assert summary["num_holdout_prompts"] == 1
        assert summary["full_decoder_coverage"] is True

    def test_plan_counts_and_dropped_ks(self, experiment) -> None:  # type: ignore[no-untyped-def]
        scope, spec, results, _ = experiment
        cal = [p for p in results["plans"] if p["prompt_set"] == "calibration"]
        assert len(cal) == spec.num_plans(len(scope))
        # 21 units: k = 32, 64, 128 are dropped (k >= scope is the uniform upgrade).
        key = "bf16-accumulation.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne"
        assert results["dropped_ks"][key] == [32, 64, 128]
        assert len({p["plan_id"] for p in cal}) == len(cal)

    def test_selective_and_reverse_units(self, experiment) -> None:  # type: ignore[no-untyped-def]
        _, _, results, _ = experiment
        ranking = results["sensitivity"]["bf16-accumulation"]["bf16_bf16acc_seq_rne"]
        order = [r["unit"] for r in ranking]
        kls = [r["kl_mean"] for r in ranking]
        assert kls == sorted(kls, reverse=True)
        by_id = {
            p["plan_id"]: p
            for p in results["plans"]
            if p["prompt_set"] == "calibration"
        }
        sweep = "bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne"
        most = by_id[f"bf16-accumulation.selective.{sweep}.most4"]
        least = by_id[f"bf16-accumulation.reverse.{sweep}.least4"]
        assert set(most["overridden_units"]) == set(order[:4])
        assert set(least["overridden_units"]) == set(order[-4:])
        assert most["units_overridden"] == least["units_overridden"] == 4
        # Cost grows with k along the sweep (FP32 adds are wider than BF16 adds).
        costs = [
            by_id[f"bf16-accumulation.selective.{sweep}.most{k}"]["cost"][
                "acc_add_bits_per_mac"
            ]
            for k in (1, 2, 4, 8, 16)
        ]
        assert costs == sorted(costs) and 8 < costs[0] < costs[-1] < 24

    def test_uniform_costs_are_exact(self, experiment) -> None:  # type: ignore[no-untyped-def]
        _, _, results, _ = experiment
        by_id = {
            p["plan_id"]: p
            for p in results["plans"]
            if p["prompt_set"] == "calibration"
        }
        assert (
            by_id["bf16-accumulation.uniform.bf16_bf16acc_seq_rne"]["cost"][
                "acc_add_bits_per_mac"
            ]
            == 8.0
        )
        assert (
            by_id["bf16-accumulation.uniform.bf16_fp32acc_seq_rne"]["cost"][
                "acc_add_bits_per_mac"
            ]
            == 24.0
        )
        assert (
            by_id["bf16-accumulation.uniform.bf16_bf16acc_seq_kahan"]["cost"][
                "acc_add_bits_per_mac"
            ]
            == 32.0
        )
        assert (
            by_id["weight-format.uniform.a16_wbf16_fp64acc"]["cost"][
                "weight_bits_per_param"
            ]
            == 16.0
        )
        # FP32 accumulation of BF16 operands is far more accurate than BF16 accumulation.
        assert (
            by_id["bf16-accumulation.uniform.bf16_fp32acc_seq_rne"]["local_error"][
                "accumulation"
            ]["max"]
            < 1e-5
        )

    def test_frontier_and_budget_selection(self, experiment) -> None:  # type: ignore[no-untyped-def]
        _, spec, results, _ = experiment
        for fam in spec.families:
            primary = fam.cost_axes[0]
            cal = [
                p
                for p in results["plans"]
                if p["prompt_set"] == "calibration" and p["family"] == fam.name
            ]
            mask = pareto_front(
                [(p["cost"][primary], p["logits"]["kl_mean"]) for p in cal]
            )
            assert results["frontiers"][fam.name][primary] == [
                p["plan_id"] for p, m in zip(cal, mask, strict=True) if m
            ]
            for sel in (s for s in results["selections"] if s["family"] == fam.name):
                b = next(b for b in spec.budgets if b.label == sel["budget"])
                feasible = [
                    p
                    for p in cal
                    if b.satisfied_by(
                        {
                            "kl_mean": p["logits"]["kl_mean"],
                            "greedy_flip_rate": p["logits"]["greedy_flip_rate"],
                        }
                    )
                ]
                if sel["plan_id"] is None:
                    assert not feasible
                    continue
                assert sel["cost"] == min(p["cost"][primary] for p in feasible)
                assert "holdout_satisfied" in sel
        # Every selection and primary-frontier plan was re-run on the held-out prompt.
        hold_ids = {
            p["plan_id"] for p in results["plans"] if p["prompt_set"] == "holdout"
        }
        for s in results["selections"]:
            if s["plan_id"]:
                assert s["plan_id"] in hold_ids
        # Fixed schema: a family with no feasible plan must still produce every column, so a
        # single-family CI shard's selections.csv is comparable with the full canonical run.
        keys = {frozenset(s) for s in results["selections"]}
        assert keys == {frozenset(SELECTION_FIELDS)}, keys

    def test_artifacts(self, experiment) -> None:  # type: ignore[no-untyped-def]
        _, _, results, out = experiment
        for name in (
            "manifest.json",
            "summary.json",
            "plans.csv",
            "selections.csv",
            "sensitivity.csv",
            "unit_metrics.csv",
            "plans.json",
            "report.md",
        ):
            assert (out / name).is_file(), name
        rows = _rows(out / "plans.csv")
        assert len(rows) == len(results["plans"])
        cols = rows[0].keys()
        assert {
            "cost_acc_add_bits_per_mac",
            "logit_kl_mean",
            "wall_emulator_total_s",
        } <= set(cols)
        assert not any(
            c.startswith("sim_") for c in cols
        )  # no simulated cycles claimed
        assert len(_rows(out / "sensitivity.csv")) == 21 * 4  # four sweep bases
        figs = sorted(p.name for p in (out / "figures").iterdir())
        assert "pareto_bf16-accumulation.png" in figs
        assert "selective_sweep_weight-format.png" in figs
        report = (out / "report.md").read_text()
        for needle in (
            "Validity checks",
            "not hardware",
            "Budget selections",
            "held-out",
        ):
            assert needle in report
        manifest = json.loads((out / "manifest.json").read_text())
        assert manifest["schema_version"] == "0.5"
        assert "text" not in manifest["workload"]["calibration_prompts"][0]


class TestGatingAndValidation:
    def test_nondeterministic_baseline_skips_all_plans(
        self, tiny_llama: LlamaForCausalLM
    ) -> None:
        module = tiny_llama.model.layers[0].mlp.down_proj
        gen = torch.Generator().manual_seed(0)
        handle = module.register_forward_hook(
            lambda _m, _i, o: o + 1e-3 * torch.randn(o.shape, generator=gen)
        )
        try:
            fam = FAMILIES_BY_NAME["bf16-accumulation"]
            spec = MitigationSpec(families=(replace(fam, sweeps=()),))
            res = run_mitigation(
                tiny_llama, decoder_units(tiny_llama, [1]), CAL, [], spec
            )
        finally:
            handle.remove()
        assert not res["determinism_check"]["passed"]
        assert res["plans"] == [] and res["skipped"]

    def test_spec_validation(self, tiny_llama: LlamaForCausalLM) -> None:
        fam = FAMILIES_BY_NAME["bf16-accumulation"]
        with pytest.raises(ValueError, match="duplicate family"):
            MitigationSpec(families=(fam, fam)).validate(21)
        with pytest.raises(ValueError, match="cost axes"):
            MitigationSpec(families=(replace(fam, cost_axes=("cycles",)),)).validate(21)
        mixed = replace(
            fam,
            uniform=(*fam.uniform, FAMILIES_BY_NAME["fp8-promotion"].uniform[0]),
        )
        with pytest.raises(ValueError, match="share one operand format"):
            MitigationSpec(families=(mixed,)).validate(21)
        with pytest.raises(ValueError, match="max_plans"):
            MitigationSpec(max_plans=3).validate(21)
        with pytest.raises(ValueError, match="at least 2"):
            MitigationSpec().validate(1)
        with pytest.raises(ValueError, match="duplicate budget"):
            MitigationSpec(
                budgets=(ErrorBudget("x", 1, 0), ErrorBudget("x", 2, 0))
            ).validate(21)
        bad = NamedConfig("bad", fam.uniform[0].config, "")
        with pytest.raises(ValueError, match="duplicate uniform"):
            StrategyFamily("f", "", (bad, bad)).validate()
        with pytest.raises(ValueError, match="family name"):
            StrategyFamily("a.b", "", (bad,)).validate()
        with pytest.raises(ValueError, match="calibration"):
            run_mitigation(
                tiny_llama, decoder_units(tiny_llama), [], [], MitigationSpec()
            )

    def test_rank_units_ties_and_nan(self) -> None:
        def r(unit: str, layer: int, order: int, kl: float) -> dict[str, Any]:
            return {
                "unit": unit,
                "layer_idx": layer,
                "projection_order": order,
                "kl_mean": kl,
            }

        ranked = rank_units(
            [
                r("x", 1, 0, 0.5),
                r("n", 0, 0, math.nan),
                r("y", 0, 3, 0.5),
                r("z", 0, 1, 0.9),
            ]
        )
        assert [u["unit"] for u in ranked] == ["z", "y", "x", "n"]
        assert [u["rank"] for u in ranked] == [0, 1, 2, 3]
