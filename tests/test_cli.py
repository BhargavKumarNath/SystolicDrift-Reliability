"""v1.0 ``systolic-drift`` CLI: offline end-to-end runs on a tiny local checkpoint."""

import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from systolic_drift.cli import COMMANDS, main
from systolic_drift.cli._common import PACKAGED_PROMPT_SETS, packaged_prompts
from systolic_drift.cli.audit import parse_candidate
from systolic_drift.cli.reproduce import (
    diff_dirs,
    recorded_invocation,
    reproduction_argv,
)
from systolic_drift.experiment import load_prompts_jsonl

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> Path:
    """A 2-layer Llama checkpoint plus a whitespace word-level tokenizer, saved locally."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    root = tmp_path_factory.mktemp("tiny_ckpt")
    vocab = {"[UNK]": 0, "<s>": 1, **{f"w{i}": i for i in range(2, 64)}}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tok, unk_token="[UNK]", bos_token="<s>"
    ).save_pretrained(root)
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
    LlamaForCausalLM(cfg).eval().save_pretrained(root)
    return root


@pytest.fixture(scope="module")
def prompts_file(tmp_path_factory) -> Path:
    p = tmp_path_factory.mktemp("prompts") / "p.jsonl"
    p.write_text(
        '{"id": "a", "text": "w2 w5 w9 w3 w7 w11"}\n'
        '{"id": "b", "text": "w4 w4 w8 w15 w16 w23 w42 w60"}\n',
        encoding="utf-8",
    )
    return p


def test_help_and_version(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--help"])
    assert e.value.code == 0
    out = capsys.readouterr().out
    for name in COMMANDS:
        assert name in out
    with pytest.raises(SystemExit):
        main(["--version"])
    assert "systolic-drift" in capsys.readouterr().out


def test_unknown_command_exits_nonzero():
    with pytest.raises(SystemExit) as e:
        main(["frobnicate"])
    assert e.value.code == 2


@pytest.mark.parametrize("name", sorted(COMMANDS))
def test_every_command_has_help(name, capsys):
    with pytest.raises(SystemExit) as e:
        main([name, "--help"])
    assert e.value.code == 0
    assert f"systolic-drift {name}" in capsys.readouterr().out


def test_packaged_prompts_load():
    for name in PACKAGED_PROMPT_SETS:
        assert load_prompts_jsonl(packaged_prompts(name))
    with pytest.raises(ValueError, match="Unknown packaged"):
        packaged_prompts("nope.jsonl")


# --------------------------------------------------------------------------------------------
# simulate / configs
# --------------------------------------------------------------------------------------------


def test_simulate_json_separates_error_cost_and_time(tmp_path, capsys):
    out = tmp_path / "sim.json"
    argv = ["simulate", "--m", "5", "--k", "40", "--n", "7", "--array-size", "4x4"]
    assert main([*argv, "--acc-dtype", "bf16", "--json", "--output", str(out)]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed == json.loads(out.read_text())
    assert set(printed) == {
        "operands",
        "config",
        "numerical_error",
        "simulated_cost",
        "measured_wall_time_s",
    }
    assert "cycles" not in json.dumps(printed["numerical_error"])
    assert printed["simulated_cost"]["total_cycles"] > 0
    assert (
        printed["numerical_error"]["vs_fp64_of_quantized_operands"]["rel_l2_error"] > 0
    )
    # The reference engine gives the same numbers and counters.
    assert main([*argv, "--acc-dtype", "bf16", "--engine", "cycle", "--json"]) == 0
    cyc = json.loads(capsys.readouterr().out)
    assert cyc["numerical_error"] == printed["numerical_error"]
    assert cyc["simulated_cost"] == printed["simulated_cost"]


def test_simulate_npy_inputs_and_errors(tmp_path, capsys):
    import numpy as np

    rng = np.random.default_rng(0)
    np.save(tmp_path / "a.npy", rng.standard_normal((3, 8)).astype(np.float32))
    np.save(tmp_path / "b.npy", rng.standard_normal((8, 2)).astype(np.float32))
    np.save(tmp_path / "bad.npy", rng.standard_normal((5, 2)).astype(np.float32))
    a, b = str(tmp_path / "a.npy"), str(tmp_path / "b.npy")
    assert main(["simulate", "--a", a, "--b", b]) == 0
    assert "(M, K, N) = (3, 8, 2)" in capsys.readouterr().out
    assert main(["simulate", "--a", a]) == 2
    assert main(["simulate", "--a", a, "--b", str(tmp_path / "bad.npy")]) == 2
    with pytest.raises(SystemExit):
        main(["simulate", "--array-size", "16"])


def test_configs_json(capsys):
    assert main(["configs", "--json"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert "v0.2" in d["config_sets"] and "llama" in d["supported"]["model_types"]


def test_parse_candidate():
    assert parse_candidate("bf16:dtype=bfloat16", 0) == ("bf16", "dtype=bfloat16")
    assert parse_candidate("dtype=bfloat16,prefill=1", 0) == (
        "bfloat16-1",
        "dtype=bfloat16,prefill=1",
    )
    with pytest.raises(ValueError, match="Empty label"):
        parse_candidate(":dtype=bfloat16", 0)


# --------------------------------------------------------------------------------------------
# Experiments on a local checkpoint, reproduce and diff
# --------------------------------------------------------------------------------------------


def _only_dir(root: Path) -> Path:
    dirs = [p for p in root.iterdir() if p.is_dir()]
    assert len(dirs) == 1, dirs
    return dirs[0]


def test_audit_end_to_end(tiny_checkpoint, prompts_file, tmp_path):
    out_root = tmp_path / "audit"
    code = main(
        [
            "audit",
            "--model-id",
            str(tiny_checkpoint),
            "--prompts",
            str(prompts_file),
            "--candidate",
            "bf16:dtype=bfloat16",
            "--candidate",
            "decode:prefill=1",
            "--generate-tokens",
            "2",
            "--no-figures",
            "--output-root",
            str(out_root),
        ]
    )
    assert code == 0
    exp = _only_dir(out_root)
    manifest = json.loads((exp / "manifest.json").read_text())
    inv = manifest["spec"]["notes"]["invocation"]
    assert inv["subcommand"] == "audit"
    with open(exp / "comparisons.csv", newline="") as f:
        rows = {r["candidate"]: r for r in csv.DictReader(f)}
    assert set(rows) == {"bf16", "decode"}
    assert float(rows["bf16"]["token_delta_max_abs"]) > 0
    with open(exp / "token_metrics.csv", newline="") as f:
        # (6 + 2 - 1) + (8 + 2 - 1) scored tokens per candidate
        assert sum(1 for _ in csv.DictReader(f)) == 2 * 16


def test_impact_reproduce_and_diff(tiny_checkpoint, prompts_file, tmp_path, capsys):
    out_root = tmp_path / "impact"
    argv = [
        "impact",
        "--model-id",
        str(tiny_checkpoint),
        "--prompts",
        str(prompts_file),
        "--layers",
        "0,1",
        "--projections",
        "q_proj,down_proj",
        "--configs",
        "bf16in_bf16acc_ws,fp32in_fp64acc_ws",
        "--no-figures",
        "--output-root",
        str(out_root),
    ]
    assert main(argv) == 0
    original = _only_dir(out_root)
    capsys.readouterr()

    rep_root = tmp_path / "rep"
    assert (
        main(["reproduce", str(original), "--output-root", str(rep_root), "--diff"])
        == 0
    )
    out = capsys.readouterr().out
    assert "IDENTICAL within tolerance" in out
    reproduced = _only_dir(rep_root)
    assert diff_dirs(original, reproduced)["identical"]

    # A perturbed copy is detected, and wall-clock columns are ignored.
    broken = tmp_path / "broken"
    shutil.copytree(reproduced, broken)
    path = broken / "projection_metrics.csv"
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    rows[0]["logit_kl_mean"] = str(float(rows[0]["logit_kl_mean"]) * 1.5 + 1e-9)
    rows[0]["wall_intervention_forward_total_s"] = "999"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    report = diff_dirs(original, broken)
    assert not report["identical"]
    diffs = next(f for f in report["files"] if f["file"] == "projection_metrics.csv")
    assert set(diffs["differences"]) == {"logit_kl_mean"}
    assert diff_dirs(original, broken, rtol=0.6, atol=1e-8)["identical"]
    assert main(["diff", str(original), str(broken)]) == 1

    # An override after the recorded arguments is applied (dry run prints it).
    assert main(["reproduce", str(original), "--dry-run", "--", "--top-k", "3"]) == 0
    assert "--top-k 3" in capsys.readouterr().out


def test_reproduce_legacy_manifests():
    """v0.2 to v0.5 manifests recorded `python scripts/run_*.py ...`; they map to subcommands."""
    m = json.loads(
        (
            REPO
            / "results/model_impact/experiment_20261128T150446Z_cd7dfd45/manifest.json"
        ).read_text()
    )
    assert recorded_invocation(m) == ("impact", [])
    cmd, argv = reproduction_argv(m, Path("out"), ["--device", "mps"])
    assert cmd == "impact"
    assert argv == [
        "--revision",
        "93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
        "--output-root",
        "out",
        "--device",
        "mps",
    ]
    m5 = json.loads(
        (
            REPO
            / "results/mitigation/experiment_20261129T081501Z_cbab3aae/manifest.json"
        ).read_text()
    )
    cmd, argv = reproduction_argv(m5, Path("o"), [])
    assert cmd == "mitigate"
    assert argv.count("--output-root") == 1 and argv[-1] == "o"
    with pytest.raises(ValueError, match="no command"):
        recorded_invocation({})


@pytest.mark.parametrize(
    "script",
    [
        "run_model_impact.py",
        "run_batch_invariance.py",
        "run_mitigation.py",
        "run_arithmetic_study.py",
        "run_experiments.py",
    ],
)
def test_script_shims_keep_working(script):
    res = subprocess.run(
        [sys.executable, str(REPO / "scripts" / script), "--help"],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert res.returncode == 0, res.stderr
    assert "usage:" in res.stdout
