"""v1.1 usability: ``demo``, ``report`` / ``--html`` and the bring-your-own-model checkpoint.

All offline: the demo builds its model in memory and the checkpoint script writes a tiny local
model. HF_HUB_OFFLINE is set so that an accidental Hub access fails instead of downloading.
"""

import csv
import importlib.util
import json
import re
from pathlib import Path

import pytest
import torch

from systolic_drift.cli import COMMANDS, main
from systolic_drift.cli import demo as demo_cli
from systolic_drift.html_report import detect_kind, markdown_to_html, render_html

REPO = Path(__file__).resolve().parents[1]
CANONICAL = {
    "audit": REPO / "results/conformance/experiment_20261129T111645Z_fe110df5",
    "batch-audit": REPO
    / "results/batch_invariance/experiment_20261128T234128Z_0e3dd5d7",
    "impact": REPO / "results/model_impact/experiment_20261128T150446Z_cd7dfd45",
    "mitigate": REPO / "results/mitigation/experiment_20261129T081501Z_cbab3aae",
    "study": REPO / "results/arithmetic_study/experiment_20261129T002720Z_202f47d1",
}


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")


def _external_refs(doc: str) -> list[str]:
    """Resource URLs (src=, CSS url(), @import) that are not data: URIs. Hyperlinks are allowed."""
    refs = re.findall(r'\bsrc="([^"]*)"', doc)
    refs += re.findall(r"url\(([^)]*)\)", doc)
    refs += re.findall(r"@import\s+([^;]+)", doc)
    return [r for r in refs if not r.startswith("data:")]


# --------------------------------------------------------------------------------------------
# demo
# --------------------------------------------------------------------------------------------


def test_demo_model_and_tokenizer_are_seeded_and_offline():
    a, b, c = (demo_cli.build_model(s) for s in (0, 0, 1))
    sa, sb, sc = a.state_dict(), b.state_dict(), c.state_dict()
    assert all(torch.equal(sa[k], sb[k]) for k in sa)
    assert not all(torch.equal(sa[k], sc[k]) for k in sa)
    assert a.config.num_hidden_layers == 4 and a.config.hidden_size == 128
    bf = demo_cli.build_model(0, "bfloat16")
    assert next(bf.parameters()).dtype == torch.bfloat16
    # Weights are initialised in FP32 and then rounded, so BF16 is the rounded FP32 model.
    k = "model.layers.0.mlp.down_proj.weight"
    assert torch.equal(bf.state_dict()[k], sa[k].to(torch.bfloat16))

    tok = demo_cli.build_tokenizer()
    text = "Café 42\n"
    ids = tok(text, add_special_tokens=True)["input_ids"]
    assert ids == [0, *(2 + b for b in text.encode("utf-8"))]
    assert tok.decode(ids[1:]) == text
    assert len(tok) == demo_cli.vocab_size()


def test_demo_rng_is_left_untouched():
    torch.manual_seed(123)
    expected = torch.rand(3)
    torch.manual_seed(123)
    demo_cli.build_model(7)
    assert torch.equal(torch.rand(3), expected)


@pytest.fixture(scope="module")
def demo_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("demo")
    mp = pytest.MonkeyPatch()
    mp.setenv("HF_HUB_OFFLINE", "1")
    try:
        code = main(["demo", "--output-root", str(root), "--no-figures", "--html"])
    finally:
        mp.undo()
    (out,) = root.glob("experiment_*")
    return code, out


def test_demo_writes_a_complete_result_directory(demo_run, capsys):
    code, out = demo_run
    assert code == 0
    for name in (
        "manifest.json",
        "summary.json",
        "report.md",
        "report.html",
        "demo_audit.csv",
        "demo_batch.csv",
        "demo_formats.csv",
        "demo_mitigation.csv",
    ):
        assert (out / name).is_file(), name
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["experiment"] == "demo"
    assert manifest["model"]["random_weights"] is True
    assert manifest["spec"]["notes"]["invocation"]["subcommand"] == "demo"
    for rel in manifest["sections"].values():
        section = out / rel
        assert (section / "manifest.json").is_file()
        assert (section / "report.md").is_file()
    summary = json.loads((out / "summary.json").read_text())
    assert all(summary["checks"].values())

    with open(out / "demo_formats.csv", newline="") as f:
        labels = [r["config_label"] for r in csv.DictReader(f)]
    assert labels == [label for label, _ in demo_cli.FORMAT_LADDER]
    with open(out / "demo_audit.csv", newline="") as f:
        audit = {r["candidate"]: r for r in csv.DictReader(f)}
    assert set(audit) == {label for label, _ in demo_cli.AUDIT_CANDIDATES}
    # KV-cache decode reorders FP32 reductions; BF16 changes precision: far larger deltas.
    assert float(audit["bf16"]["delta_max_abs"]) > 100 * float(
        audit["decode"]["delta_max_abs"]
    )

    report = (out / "report.md").read_text()
    assert demo_cli.RANDOM_WEIGHTS_NOTE in report
    assert "No result is a hardware measurement" in report
    doc = (out / "report.html").read_text()
    assert "Random weights." in doc and "Software emulation, not hardware." in doc
    assert _external_refs(doc) == []


def test_demo_is_reproducible(demo_run, tmp_path, capsys):
    _, out = demo_run
    code = main(
        [
            "reproduce",
            str(out),
            "--output-root",
            str(tmp_path),
            "--diff",
            "--",
            "--no-figures",
        ]
    )
    assert code == 0
    assert "IDENTICAL within tolerance" in capsys.readouterr().out


def test_demo_is_registered_and_fast_enough(demo_run):
    assert COMMANDS["demo"].reproducible
    _, out = demo_run
    wall = json.loads((out / "manifest.json").read_text())[
        "measured_experiment_wall_time_s"
    ]
    assert wall < 120  # the target is under 60 s on a laptop CPU; leave CI headroom


# --------------------------------------------------------------------------------------------
# HTML report
# --------------------------------------------------------------------------------------------


def _img(src: str, alt: str) -> str:
    return f"[IMG {src}]"


def test_markdown_subset():
    doc = markdown_to_html(
        "# Title\n\n"
        "Text with `a*b*c`, **PASS**, *em* and [`x.md`](x.md).\n\n"
        "| A | max \\|d\\| |\n| --- | --- |\n| `1` | 2 |\n\n"
        "- one\n  continued\n- two\n\n"
        "1. first\n\n"
        "> quoted\n\n"
        "```bash\nrun <x> && y\n```\n\n"
        "![fig](figures/f.png)\n",
        _img,
    )
    assert "<h2>Title</h2>" in doc
    assert "<code>a*b*c</code>" in doc and "<strong>PASS</strong>" in doc
    assert "<em>em</em>" in doc
    assert '<a href="x.md"><code>x.md</code></a>' in doc
    assert "<th>max |d|</th>" in doc and "<td><code>1</code></td>" in doc
    assert "<li>one continued</li>" in doc and "<ol><li>first</li></ol>" in doc
    assert "<blockquote>quoted</blockquote>" in doc
    assert "run &lt;x&gt; &amp;&amp; y" in doc
    assert "[IMG figures/f.png]" in doc


def test_report_escapes_html_in_markdown():
    doc = markdown_to_html("<script>alert(1)</script> and [x](javascript:1)", _img)
    assert "<script>" not in doc
    assert "&lt;script&gt;" in doc


@pytest.mark.parametrize("kind", sorted(CANONICAL))
def test_report_renders_every_canonical_kind(kind, tmp_path):
    src = CANONICAL[kind]
    before = sorted(p.name for p in src.rglob("*"))
    manifest = json.loads((src / "manifest.json").read_text())
    assert detect_kind(src, manifest) == kind
    out = tmp_path / "r.html"
    assert main(["report", str(src), "--out", str(out)]) == 0
    doc = out.read_text()
    assert "Software emulation, not hardware." in doc
    assert "Random weights." not in doc
    assert "systolic-drift reproduce" in doc
    assert "Manifest summary" in doc and "Key results" in doc
    assert _external_refs(doc) == []
    figures = list((src / "figures").glob("*.png"))
    assert doc.count('src="data:image/png;base64,') == len(figures)
    assert sorted(p.name for p in src.rglob("*")) == before  # source left untouched


def test_report_remote_images_become_links(tmp_path):
    d = tmp_path / "r"
    d.mkdir()
    (d / "manifest.json").write_text(json.dumps({"experiment": "conformance"}))
    (d / "report.md").write_text("![remote](https://example.com/x.png)\n")
    doc = render_html(d)
    assert _external_refs(doc) == []
    assert '<a href="https://example.com/x.png">remote</a>' in doc


def test_report_cli_errors(tmp_path, capsys):
    assert main(["report", str(tmp_path)]) == 2
    assert "no manifest.json" in capsys.readouterr().err
    (tmp_path / "manifest.json").write_text("{}")
    assert main(["report", str(tmp_path)]) == 2
    assert "not a recognised result directory" in capsys.readouterr().err


def test_study_html_flag(tmp_path, capsys):
    assert (
        main(["study", "--output-root", str(tmp_path), "--no-figures", "--html"]) == 0
    )
    (out,) = tmp_path.glob("experiment_*")
    assert (out / "report.html").is_file()
    printed = capsys.readouterr().out
    assert f"HTML report: {out / 'report.html'}" in printed
    assert f"Report: {out / 'report.md'}" in printed


# --------------------------------------------------------------------------------------------
# Bring your own model: scripts/make_tiny_checkpoint.py
# --------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> Path:
    spec = importlib.util.spec_from_file_location(
        "make_tiny_checkpoint", REPO / "scripts/make_tiny_checkpoint.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    root = tmp_path_factory.mktemp("byom")
    a = mod.make_checkpoint(root / "a", seed=0)
    b = mod.make_checkpoint(root / "b", seed=0)
    for name in ("tokenizer.json", "model.safetensors", "config.json"):
        assert (a / name).read_bytes() == (b / name).read_bytes(), name
    return a


def test_tiny_checkpoint_tokenizer_is_trained(tiny_checkpoint):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tiny_checkpoint)
    assert len(tok) == 512
    text = "The capital of France is"
    ids = tok(text)["input_ids"]
    assert ids[0] == tok.bos_token_id
    assert len(ids) - 1 < len(text.encode())  # merges were learned
    assert tok.decode(ids, skip_special_tokens=True) == text


@pytest.mark.parametrize(
    "argv",
    [
        ["audit", "--candidate", "decode:prefill=1", "--candidate", "bf16:dtype=bfloat16",
         "--generate-tokens", "4"],
        ["batch-audit", "--no-attribution"],
        ["impact", "--config-set", "v0.4-formats", "--projections", "down_proj"],
        ["mitigate", "--families", "bf16-accumulation"],
    ],
    ids=["audit", "batch-audit", "impact", "mitigate"],
)  # fmt: skip
def test_tiny_checkpoint_runs_every_model_command(argv, tiny_checkpoint, tmp_path):
    code = main(
        [
            *argv,
            "--model",
            str(tiny_checkpoint),
            "--output-root",
            str(tmp_path),
            "--no-figures",
            "--html",
        ]
    )
    assert code == 0
    (out,) = tmp_path.glob("experiment_*")
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["model"]["model_id"] == str(tiny_checkpoint)
    assert '"model_type": "llama"' in json.dumps(manifest)
    assert (out / "report.md").is_file() and (out / "report.html").is_file()
