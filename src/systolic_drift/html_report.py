"""Render a result directory as one self-contained HTML file (v1.1).

``write_html_report(result_dir)`` reads ``manifest.json``, ``summary.json``, ``report.md`` and the
PNG figures of any result directory written by ``audit``, ``batch-audit``, ``impact``,
``mitigate``, ``study`` or ``demo`` and writes a single HTML file with:

* the "software emulation, not hardware" disclaimer (plus the random-weights note for ``demo``);
* a manifest summary (version, commit, model, revision, environment, seed, wall time);
* the exact command that produced the result and the ``reproduce --diff`` command;
* the key tables, built from ``summary.json``;
* the full ``report.md`` rendered to HTML, with every figure embedded as base64.

The file has no external stylesheet, font, script or image: it renders offline. Hyperlinks in
``report.md`` are kept as links. Standard library only, so it imports without PyTorch,
Transformers or Matplotlib (tests/test_architecture.py).
"""

import base64
import html
import json
import math
import re
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

MISSION = (
    "SystolicDrift measures how arithmetic choices (operand format, accumulator precision, "
    "reduction order, batch shape, execution path) change the numerics of LLM inference. "
    "All arithmetic is software emulation on CPU or MPS. No result is a hardware measurement."
)
RANDOM_WEIGHTS_NOTE = (
    "This run used a random-weight model, so its numbers demonstrate the method and are not "
    "findings about real LLMs."
)

# The repository figure palette (scripts/make_showcase_figures.py).
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6")
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

KIND_TITLES = {
    "demo": "Demo on a random-weight model",
    "audit": "Log-probability conformance audit",
    "batch-audit": "Batch invariance audit",
    "impact": "Projection impact",
    "mitigate": "Selective-precision mitigation",
    "study": "Matmul-level arithmetic study",
}
_EXPERIMENT_KINDS = {
    "demo": "demo",
    "conformance": "audit",
    "batch_invariance": "batch-audit",
    "mitigation": "mitigate",
    "arithmetic_study": "study",
}


# --------------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------------


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def detect_kind(result_dir: Path, manifest: dict[str, Any]) -> str:
    """The command that wrote ``result_dir``; raises ``ValueError`` if it is not recognised."""
    exp = manifest.get("experiment") or manifest.get("kind")
    if exp in _EXPERIMENT_KINDS:
        return _EXPERIMENT_KINDS[exp]
    if (result_dir / "projection_metrics.csv").exists():
        return "impact"  # v0.2 and v0.4 impact manifests carry no experiment field
    raise ValueError(
        f"{result_dir} is not a recognised result directory (audit, batch-audit, impact, "
        "mitigate, study or demo)"
    )


def _notes(manifest: dict[str, Any]) -> dict[str, Any]:
    spec = manifest.get("spec")
    if isinstance(spec, dict) and isinstance(spec.get("notes"), dict):
        return spec["notes"]
    return {}


def recorded_command(manifest: dict[str, Any]) -> str | None:
    """The command line recorded in the manifest, if any."""
    cmd = _notes(manifest).get("command") or manifest.get("command")
    return cmd if isinstance(cmd, str) else None


# --------------------------------------------------------------------------------------------
# Formatting
# --------------------------------------------------------------------------------------------


def _e(x: Any) -> str:
    return html.escape(str(x), quote=True)


def fmt(x: Any) -> str:
    """Compact cell text: scientific notation for small or large floats."""
    if x is None:
        return "n/a"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, float):
        if math.isnan(x):
            return "nan"
        if x == 0:
            return "0"
        if abs(x) < 1e-3 or abs(x) >= 1e5:
            return f"{x:.3e}"
        return f"{x:.4g}"
    return str(x)


def _table(header: Sequence[str], rows: Iterable[Sequence[Any]], cls: str = "") -> str:
    head = "".join(f"<th>{_e(h)}</th>" for h in header)
    body = "".join(
        "<tr>" + "".join(f"<td>{_e(fmt(c))}</td>" for c in r) + "</tr>" for r in rows
    )
    c = f' class="{cls}"' if cls else ""
    return f'<div class="scroll"><table{c}><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def _checks(checks: dict[str, Any]) -> str:
    if not checks:
        return ""
    items = []
    for k, v in checks.items():
        if isinstance(v, bool):
            badge = (
                '<span class="pass">PASS</span>'
                if v
                else '<span class="fail">FAIL</span>'
            )
        else:
            badge = f"<code>{_e(v)}</code>"
        items.append(f"<li>{badge} <code>{_e(k)}</code></li>")
    return '<ul class="checks">' + "".join(items) + "</ul>"


# --------------------------------------------------------------------------------------------
# Minimal Markdown (the subset written by the report writers)
# --------------------------------------------------------------------------------------------

_INLINE = re.compile(
    r"(?P<code>`(?P<ctext>[^`]*)`)"
    r"|(?P<img>!\[(?P<ialt>[^\]]*)\]\((?P<isrc>[^)\s]+)\))"
    r"|(?P<link>\[(?P<ltext>[^\]]+)\]\((?P<href>[^)\s]+)\))"
    r"|(?P<bold>\*\*(?P<btext>[^*]+)\*\*)"
    r"|(?P<em>(?<![\w*])\*(?P<etext>[^*\s][^*]*)\*(?![\w*]))"
)


def _inline(text: str, image: Callable[[str, str], str]) -> str:
    """Code spans, images, links and emphasis, matched left to right.

    A code span's content is literal; a link's text may itself contain code spans.
    """
    out, pos = [], 0
    for m in _INLINE.finditer(text):
        out.append(_e(text[pos : m.start()]))
        if m.group("code") is not None:
            out.append(f"<code>{_e(m.group('ctext'))}</code>")
        elif m.group("img"):
            out.append(image(m.group("isrc"), m.group("ialt")))
        elif m.group("link"):
            out.append(
                f'<a href="{_e(m.group("href"))}">{_inline(m.group("ltext"), image)}</a>'
            )
        elif m.group("bold"):
            out.append(f"<strong>{_inline(m.group('btext'), image)}</strong>")
        else:
            out.append(f"<em>{_inline(m.group('etext'), image)}</em>")
        pos = m.end()
    out.append(_e(text[pos:]))
    return "".join(out)


def _split_row(line: str) -> list[str]:
    """Cells of a Markdown table row; ``\\|`` is a literal pipe inside a cell."""
    row = line.strip()
    row = row.removeprefix("|")
    row = row[:-1] if row.endswith("|") and not row.endswith("\\|") else row
    return [c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", row)]


def markdown_to_html(text: str, image: Callable[[str, str], str]) -> str:
    """Headings, paragraphs, lists, tables, fenced code, block quotes, images and links."""
    lines = text.splitlines()
    out: list[str] = []
    i = 0
    para: list[str] = []

    def flush() -> None:
        if para:
            out.append("<p>" + _inline(" ".join(para), image) + "</p>")
            para.clear()

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if stripped.startswith("```"):
            flush()
            lang = stripped[3:].strip()
            block = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                block.append(lines[i])
                i += 1
            cls = f' class="lang-{_e(lang)}"' if lang else ""
            out.append(f"<pre><code{cls}>{_e(chr(10).join(block))}</code></pre>")
            i += 1
            continue
        if not stripped:
            flush()
            i += 1
            continue
        heading = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if heading:
            flush()
            level = min(len(heading.group(1)) + 1, 6)  # the page title is the only <h1>
            out.append(f"<h{level}>{_inline(heading.group(2), image)}</h{level}>")
            i += 1
            continue
        if (
            stripped.startswith("|")
            and i + 1 < len(lines)
            and re.match(r"^\|?\s*:?-{3,}", lines[i + 1].strip())
        ):
            flush()
            header = _split_row(stripped)
            i += 2
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(_split_row(lines[i]))
                i += 1
            head = "".join(f"<th>{_inline(h, image)}</th>" for h in header)
            body = "".join(
                "<tr>" + "".join(f"<td>{_inline(c, image)}</td>" for c in r) + "</tr>"
                for r in rows
            )
            out.append(
                f'<div class="scroll"><table><thead><tr>{head}</tr></thead>'
                f"<tbody>{body}</tbody></table></div>"
            )
            continue
        bullet = re.match(r"^([-*]|\d+\.)\s+(.*)$", stripped)
        if bullet:
            flush()
            ordered = bullet.group(1)[0].isdigit()
            items = []
            while i < len(lines):
                m = re.match(r"^([-*]|\d+\.)\s+(.*)$", lines[i].strip())
                if not m or not lines[i].strip():
                    break
                item = [m.group(2)]
                i += 1
                # Continuation lines (indented, not a new item) belong to the item.
                while (
                    i < len(lines)
                    and lines[i].startswith(("  ", "\t"))
                    and lines[i].strip()
                    and not re.match(r"^([-*]|\d+\.)\s+", lines[i].strip())
                ):
                    item.append(lines[i].strip())
                    i += 1
                items.append("<li>" + _inline(" ".join(item), image) + "</li>")
            tag = "ol" if ordered else "ul"
            out.append(f"<{tag}>" + "".join(items) + f"</{tag}>")
            continue
        if stripped.startswith(">"):
            flush()
            quote = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                quote.append(lines[i].strip()[1:].strip())
                i += 1
            out.append(
                "<blockquote>" + _inline(" ".join(quote), image) + "</blockquote>"
            )
            continue
        para.append(stripped)
        i += 1
    flush()
    return "\n".join(out)


# --------------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------------

_MIME = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".svg": "image/svg+xml",
}


class _Figures:
    """Embeds local images as data URIs and remembers which ones were used."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.used: set[Path] = set()

    def data_uri(self, path: Path) -> str:
        mime = _MIME.get(path.suffix.lower(), "application/octet-stream")
        return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode(
            "ascii"
        )

    def figure(self, path: Path, caption: str) -> str:
        self.used.add(path.resolve())
        return (
            f'<figure><img src="{self.data_uri(path)}" alt="{_e(caption)}">'
            f"<figcaption>{_e(caption)}</figcaption></figure>"
        )

    def __call__(self, src: str, alt: str) -> str:
        if re.match(r"^[a-z][a-z0-9+.-]*:", src, re.IGNORECASE):
            # Never fetch remote images: show a link instead, so the page stays offline.
            return f'<a href="{_e(src)}">{_e(alt or src)}</a>'
        path = (self.root / src).resolve()
        if not path.is_file() or self.root not in path.parents:
            return f"<em>[missing figure: {_e(src)}]</em>"
        return self.figure(path, alt or path.name)


# --------------------------------------------------------------------------------------------
# Sections
# --------------------------------------------------------------------------------------------


def _manifest_rows(
    manifest: dict[str, Any], summary: dict[str, Any]
) -> list[tuple[str, str]]:
    env = manifest.get("environment") or {}
    model = manifest.get("model") or {}
    git = manifest.get("git") or env.get("git") or {}
    rows: list[tuple[str, str]] = [
        (
            "Experiment id",
            manifest.get("experiment_id") or summary.get("experiment_id") or "n/a",
        ),
        (
            "systolic-drift version",
            manifest.get("systolic_drift_version")
            or env.get("systolic_drift_version")
            or "n/a",
        ),
    ]
    if git:
        commit = git.get("commit") or "n/a"
        dirty = git.get("dirty")
        rows.append(
            ("Git commit", f"{commit}" + (" (uncommitted changes)" if dirty else ""))
        )
    if model:
        name = model.get("model_id", "n/a")
        if model.get("random_weights"):
            name += f" (random weights, seed {model.get('weights_seed')})"
        rows.append(("Model", name))
        rev = model.get("resolved_revision") or model.get("requested_revision")
        if rev:
            rows.append(("Model revision", rev))
        arch = [
            f"{k.replace('_', ' ')} {model[k]}"
            for k in ("num_hidden_layers", "hidden_size", "vocab_size")
            if model.get(k) is not None
        ]
        if arch:
            rows.append(
                ("Architecture", f"{model.get('model_type', '')}: " + ", ".join(arch))
            )
        if model.get("dtype"):
            rows.append(("Model dtype", model["dtype"]))
    paths = manifest.get("paths")
    if isinstance(paths, dict) and paths:
        rows.append(("Reference path", str(paths.get("reference", {}).get("spec", ""))))
    elif env.get("device"):
        rows.append(("Device", env["device"]))
    software = [
        f"{k} {env[k]}"
        for k in ("python", "torch", "transformers", "numpy")
        if env.get(k)
    ]
    if software:
        rows.append(("Software", ", ".join(software)))
    if env.get("platform"):
        rows.append(("Platform", env["platform"]))
    if "seed" in manifest:
        rows.append(("Seed", str(manifest["seed"])))
    prompts = (manifest.get("workload") or {}).get("prompts")
    if isinstance(prompts, list):
        rows.append(("Prompts", f"{len(prompts)} (ids and token ids in manifest.json)"))
    wall = manifest.get("measured_experiment_wall_time_s") or env.get(
        "measured_wall_time_s"
    )
    if wall is not None:
        rows.append(
            ("Measured wall time", f"{wall} s on this machine (not a hardware cost)")
        )
    return [(k, str(v)) for k, v in rows]


def _key_tables(kind: str, summary: dict[str, Any]) -> str:
    parts: list[str] = []
    if kind == "audit":
        rows = []
        for c in summary.get("comparisons", []):
            t, d = c.get("token", {}), c.get("distribution", {})
            rows.append(
                [
                    c.get("candidate"),
                    c.get("valid"),
                    t.get("delta_max_abs"),
                    f"{fmt(t.get('ratio_min'))} to {fmt(t.get('ratio_max'))}",
                    d.get("kl_mean"),
                    f"{d.get('greedy_flip_count')}/{d.get('num_positions')}",
                    d.get("logit_rel_l2"),
                ]
            )
        parts.append(
            f"<p>{_e(summary.get('num_sequences'))} sequences, "
            f"{_e(summary.get('num_scored_tokens'))} scored tokens. "
            "<code>delta = logp_ref - logp_cand</code>, <code>ratio = exp(-delta)</code>.</p>"
        )
        parts.append(
            _table(
                [
                    "Candidate",
                    "Valid",
                    "Max |delta|",
                    "Ratio range",
                    "Mean KL",
                    "Greedy flips",
                    "Logit rel L2",
                ],
                rows,
            )
        )
    elif kind == "batch-audit":
        rows = []
        for dim, by_base in (summary.get("per_dimension") or {}).items():
            for base, s in by_base.items():
                rows.append(
                    [
                        dim,
                        base.replace("_", " "),
                        f"{s.get('bitwise_equal')}/{s.get('comparisons')}",
                        f"{s.get('positions_differing')}/{s.get('positions_compared')}",
                        s.get("max_logit_abs_error"),
                        s.get("max_kl"),
                        s.get("greedy_flips"),
                    ]
                )
        parts.append(
            _table(
                [
                    "Dimension",
                    "Baseline",
                    "Bitwise equal",
                    "Positions differing",
                    "Max |logit error|",
                    "Max KL",
                    "Greedy flips",
                ],
                rows,
            )
        )
    elif kind == "impact":
        ivs = [r for r in summary.get("interventions", []) if "kl_mean" in r]
        ivs.sort(key=lambda r: -(r.get("kl_mean") or 0.0))
        rows = [
            [
                r.get("intervention_id"),
                r.get("injected_rel_l2"),
                r.get("logit_rel_l2"),
                r.get("kl_mean"),
                r.get("greedy_flip_count"),
                r.get("propagation_ratio"),
            ]
            for r in ivs[:12]
        ]
        parts.append(
            f"<p>{_e(summary.get('interventions_ok'))} interventions ran, "
            f"{_e(summary.get('interventions_skipped'))} skipped. Largest mean KL first"
            + (f" (top 12 of {len(ivs)})" if len(ivs) > 12 else "")
            + ".</p>"
        )
        parts.append(
            _table(
                [
                    "Intervention",
                    "Injected rel L2",
                    "Logit rel L2",
                    "Mean KL",
                    "Greedy flips",
                    "Propagation ratio",
                ],
                rows,
            )
        )
    elif kind == "mitigate":
        floor = summary.get("noise_floor_kl_mean")
        if isinstance(floor, dict):
            parts.append(
                "<p>Emulation noise floor (mean KL): "
                + ", ".join(f"{_e(k)} {_e(fmt(v))}" for k, v in floor.items())
                + ".</p>"
            )
        rows = [
            [
                s.get("family"),
                s.get("budget"),
                (s.get("plan_id") or "none within budget"),
                f"{fmt(s.get('cost'))} ({s.get('cost_axis')})",
                s.get("kl_mean"),
                s.get("greedy_flip_rate"),
                s.get("holdout_kl_mean"),
                s.get("holdout_satisfied"),
            ]
            for s in summary.get("selections", [])
        ]
        parts.append(
            _table(
                [
                    "Family",
                    "Budget",
                    "Cheapest plan",
                    "Cost",
                    "Mean KL",
                    "Flip rate",
                    "Held-out mean KL",
                    "Held-out ok",
                ],
                rows,
            )
        )
    elif kind == "study":
        for group, entries in summary.items():
            if not isinstance(entries, dict) or not entries:
                continue
            first = next(iter(entries.values()))
            if not isinstance(first, dict):
                continue
            cols = list(first)
            rows = [[label, *(v.get(c) for c in cols)] for label, v in entries.items()]
            parts.append(f"<h3>{_e(group.replace('_', ' '))}</h3>")
            parts.append(_table(["Configuration", *cols], rows))
    elif kind == "demo":
        parts.append(
            "<p>Each section below is a complete result directory "
            "(see <code>manifest.json</code> <code>sections</code>); the compact tables are in "
            "the report. The same data is in <code>demo_*.csv</code>.</p>"
        )
    return "\n".join(parts)


def _files(result_dir: Path) -> str:
    rows = []
    for p in sorted(result_dir.iterdir()):
        if p.is_file() and p.suffix in (".csv", ".json", ".md"):
            rows.append([p.name, f"{p.stat().st_size / 1024:.1f} KB"])
    return _table(["File", "Size"], rows) if rows else ""


_CSS = f"""
:root {{ --ink: {INK}; --ink2: {INK_2}; --grid: {GRID}; --surface: {SURFACE};
  --accent: {SERIES[0]}; --warn: {SERIES[1]}; --ok: {SERIES[2]}; --caution: {SERIES[3]}; }}
* {{ box-sizing: border-box; }}
body {{ margin: 0; background: var(--surface); color: var(--ink);
  font: 15px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; }}
main {{ max-width: 1080px; margin: 0 auto; padding: 32px 24px 64px; }}
h1 {{ font-size: 26px; margin: 0 0 4px; letter-spacing: -0.01em; }}
h2 {{ font-size: 19px; margin: 36px 0 10px; padding-bottom: 6px; border-bottom: 1px solid var(--grid); }}
h3 {{ font-size: 16px; margin: 24px 0 8px; }}
h4, h5, h6 {{ font-size: 15px; margin: 18px 0 6px; }}
.sub {{ color: var(--ink2); margin: 0 0 20px; }}
.banner {{ border-left: 4px solid var(--warn); background: #fff; padding: 12px 16px; margin: 16px 0;
  border-radius: 0 6px 6px 0; box-shadow: 0 0 0 1px var(--grid); }}
.banner strong {{ color: var(--warn); }}
.random {{ border-left-color: var(--caution); }}
.random strong {{ color: #9a6a00; }}
code, pre {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 13px; }}
code {{ background: #f1f0ec; padding: 1px 4px; border-radius: 3px; }}
pre {{ background: #f1f0ec; padding: 12px 14px; border-radius: 6px; overflow-x: auto; }}
pre code {{ background: none; padding: 0; }}
.scroll {{ overflow-x: auto; margin: 10px 0 16px; }}
table {{ border-collapse: collapse; font-size: 13px; font-variant-numeric: tabular-nums; }}
th, td {{ padding: 5px 10px; border-bottom: 1px solid var(--grid); text-align: left; vertical-align: top; }}
th {{ background: #f1f0ec; color: var(--ink2); font-weight: 600; white-space: nowrap; }}
tbody tr:hover {{ background: #f6f5f1; }}
table.kv th {{ background: none; color: var(--ink2); width: 210px; }}
figure {{ margin: 16px 0 24px; }}
figure img {{ max-width: 100%; height: auto; border: 1px solid var(--grid); border-radius: 6px; background: #fff; }}
figcaption {{ color: var(--ink2); font-size: 12px; margin-top: 4px; }}
blockquote {{ margin: 12px 0; padding: 8px 14px; border-left: 4px solid var(--caution); background: #fff; }}
a {{ color: var(--accent); }}
.checks {{ list-style: none; padding: 0; columns: 2; }}
.checks li {{ margin: 2px 0; }}
.pass, .fail {{ display: inline-block; min-width: 42px; text-align: center; font-size: 11px; font-weight: 700;
  border-radius: 3px; padding: 0 4px; color: #fff; }}
.pass {{ background: var(--ok); }}
.fail {{ background: var(--warn); }}
details {{ margin: 8px 0; }}
summary {{ cursor: pointer; color: var(--ink2); }}
footer {{ margin-top: 48px; color: var(--ink2); font-size: 12px; border-top: 1px solid var(--grid); padding-top: 12px; }}
@media print {{ .scroll {{ overflow: visible; }} }}
"""


def render_html(result_dir: Path, shown_dir: str | None = None) -> str:
    """The HTML document for ``result_dir``. ``shown_dir`` is the path printed in commands."""
    result_dir = Path(result_dir)
    if not (result_dir / "manifest.json").is_file():
        raise ValueError(f"No manifest.json in {result_dir}")
    manifest = _read_json(result_dir / "manifest.json")
    summary = _read_json(result_dir / "summary.json")
    kind = detect_kind(result_dir, manifest)
    shown = shown_dir or str(result_dir)
    exp_id = (
        manifest.get("experiment_id") or summary.get("experiment_id") or result_dir.name
    )
    random_weights = bool((manifest.get("model") or {}).get("random_weights"))
    figures = _Figures(result_dir)

    report_md = result_dir / "report.md"
    report_html = (
        markdown_to_html(report_md.read_text(encoding="utf-8"), figures)
        if report_md.exists()
        else "<p>No report.md in this directory.</p>"
    )
    extra = [
        p
        for p in sorted((result_dir / "figures").glob("*.png"))
        if p.resolve() not in figures.used
    ]
    extra_html = "".join(figures.figure(p, p.name) for p in extra)

    command = recorded_command(manifest)
    repro = [f"systolic-drift reproduce {shown} --diff"]
    commands = (
        (
            f"<p>Recorded command:</p><pre><code>{_e(command)}</code></pre>"
            if command
            else ""
        )
        + "<p>Re-run from the manifest and compare every CSV with this result:</p>"
        + f"<pre><code>{_e(chr(10).join(repro))}</code></pre>"
        + "<p>Regenerate this page:</p>"
        + f"<pre><code>{_e(f'systolic-drift report {shown}')}</code></pre>"
    )

    banner = (
        '<div class="banner"><strong>Software emulation, not hardware.</strong> '
        f"{_e(MISSION)}</div>"
    )
    if random_weights or kind == "demo":
        banner += (
            '<div class="banner random"><strong>Random weights.</strong> '
            f"{_e(RANDOM_WEIGHTS_NOTE)}</div>"
        )
    kv = "".join(
        f"<tr><th>{_e(k)}</th><td>{_e(v)}</td></tr>"
        for k, v in _manifest_rows(manifest, summary)
    )
    title = f"{KIND_TITLES[kind]}: {exp_id}"
    body = [
        f"<h1>{_e(KIND_TITLES[kind])}</h1>",
        (
            f'<p class="sub">SystolicDrift result <code>{_e(exp_id)}</code> '
            f"(<code>systolic-drift {_e(kind)}</code>)</p>"
        ),
        banner,
        "<h2>Manifest summary</h2>",
        f'<div class="scroll"><table class="kv"><tbody>{kv}</tbody></table></div>',
        "<h2>Reproduce</h2>",
        commands,
        "<h2>Key results</h2>",
        _checks(checks if isinstance(checks := summary.get("checks"), dict) else {}),
        _key_tables(kind, summary),
        "<h2>Full report</h2>",
        '<div class="report">' + report_html + "</div>",
    ]
    if extra_html:
        body += ["<h2>Other figures</h2>", extra_html]
    files = _files(result_dir)
    if files:
        body += ["<h2>Files in the result directory</h2>", files]
    body.append(
        "<footer>Generated by <code>systolic-drift report</code> from "
        f"<code>{_e(shown)}</code>. Self-contained: no external stylesheets, fonts, scripts or "
        "images. All arithmetic is software emulation; no result is a hardware measurement."
        "</footer>"
    )
    return (
        '<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{_e(title)}</title>\n<style>{_CSS}</style>\n</head>\n<body>\n<main>\n"
        + "\n".join(b for b in body if b)
        + "\n</main>\n</body>\n</html>\n"
    )


def write_html_report(
    result_dir: Path, out: Path | None = None, shown_dir: str | None = None
) -> Path:
    """Write the report (default ``<result_dir>/report.html``) and return its path."""
    result_dir = Path(result_dir)
    out = Path(out) if out is not None else result_dir / "report.html"
    doc = render_html(result_dir, shown_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc, encoding="utf-8")
    return out
