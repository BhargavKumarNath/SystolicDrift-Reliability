"""Post-hoc analysis of a v0.2 result directory: position and depth structure of the deviations.

Reproduces the supporting numbers used in docs/findings/projection-impact.md:

1. Position split (from saved artifacts only): per intervention, mean KL at position 0 versus
   positions >= 1, and the positions of all greedy flips.
2. Baseline magnitudes (one baseline forward pass per prompt, token ids from manifest.json):
   * L2 norm of every intervened projection's output, per position (position 0 vs the rest).
   * L2 norm of every hidden state, so that relative hidden-state deviations in
     layer_propagation.csv can be converted to absolute deviations.

Output: ``<result_dir>/analysis/position_sensitivity.json``. The experiment artifacts themselves
are not modified. Inference only; peak memory is one FP32 model (about 1.1 GB for SmolLM2-135M).

    uv run python scripts/analyze_position_sensitivity.py \
        results/model_impact/experiment_20261128T150446Z_cd7dfd45
"""

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from systolic_drift.runtime import load_hf_model, resolve_projection


def position_split(logits_metrics: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for item in logits_metrics["per_prompt"]:
        kl0, kl_rest, flips = [], [], []
        for p in item["prompts"]:
            for pos in p["positions"]:
                (kl0 if pos["position"] == 0 else kl_rest).append(pos["kl"])
                if pos["greedy_flip"]:
                    flips.append(
                        {"prompt_id": p["prompt_id"], "position": pos["position"]}
                    )
        out[item["intervention_id"]] = {
            "kl_mean_position_0": float(np.mean(kl0)),
            "kl_mean_positions_ge_1": float(np.mean(kl_rest)),
            "kl_max_positions_ge_1": float(np.max(kl_rest)),
            "greedy_flips": flips,
        }
    return out


def baseline_magnitudes(
    model: torch.nn.Module, manifest: dict[str, Any], targets: list[tuple[int, str]]
) -> dict[str, Any]:
    captured: dict[str, list[np.ndarray]] = {f"L{i}.{p}": [] for i, p in targets}
    handles = []
    for layer, proj in targets:
        module = resolve_projection(model, layer, proj).module
        key = f"L{layer}.{proj}"
        handles.append(
            module.register_forward_hook(
                lambda _m, _i, o, key=key: captured[key].append(
                    np.linalg.norm(o[0].detach().to(torch.float64).numpy(), axis=1)
                )
            )
        )
    num_states = model.config.num_hidden_layers + 1
    hidden_sq = np.zeros(num_states)
    hidden_sq_pos0 = np.zeros(num_states)
    try:
        for prompt in manifest["workload"]["prompts"]:
            ids = torch.tensor([prompt["input_ids"]])
            with torch.inference_mode():
                out = model(input_ids=ids, use_cache=False, output_hidden_states=True)
            for i, h in enumerate(out.hidden_states):
                row_sq = np.sum(h[0].to(torch.float64).numpy() ** 2, axis=1)
                hidden_sq[i] += row_sq.sum()
                hidden_sq_pos0[i] += row_sq[0]
    finally:
        for h in handles:
            h.remove()

    projection_norms = {}
    for key, per_prompt in captured.items():
        pos0 = np.array([n[0] for n in per_prompt])
        rest = np.concatenate([n[1:] for n in per_prompt])
        projection_norms[key] = {
            "position_0_output_l2_by_prompt": pos0.tolist(),
            "positions_ge_1_output_l2_median": float(np.median(rest)),
            "position_0_to_median_ratio_by_prompt": (pos0 / np.median(rest)).tolist(),
        }
    return {
        "projection_output_norms": projection_norms,
        "hidden_state_l2_all_positions": np.sqrt(hidden_sq).tolist(),
        "hidden_state_squared_norm_fraction_at_position_0": (
            hidden_sq_pos0 / hidden_sq
        ).tolist(),
    }


def absolute_propagation(
    result_dir: Path, hidden_norms: list[float]
) -> dict[str, list[float]]:
    """Absolute hidden-state deviation ||h_test - h_ref|| = rel_l2 * ||h_ref|| per index."""
    out: dict[str, list[float]] = {}
    with open(result_dir / "layer_propagation.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            idx = int(row["hidden_state_index"])
            out.setdefault(row["intervention_id"], []).append(
                float(row["rel_l2"]) * hidden_norms[idx]
            )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("result_dir", type=Path)
    args = parser.parse_args()

    manifest = json.loads((args.result_dir / "manifest.json").read_text())
    logits_metrics = json.loads((args.result_dir / "logits_metrics.json").read_text())
    m = manifest["model"]
    if manifest["environment"]["device"] != "cpu" or m["dtype"] != "float32":
        raise SystemExit("This analysis reproduces CPU float32 experiments only")

    revision = m["resolved_revision"] or m["requested_revision"]
    model, _ = load_hf_model(m["model_id"], revision, "float32", "cpu")
    spec = manifest["spec"]
    targets = [(i, p) for i in spec["layers"] for p in spec["projections"]]
    magnitudes = baseline_magnitudes(model, manifest, targets)

    payload = {
        "source_experiment": manifest["experiment_id"],
        "model_revision": revision,
        "position_split": position_split(logits_metrics),
        **magnitudes,
        "hidden_state_abs_deviation_l2": absolute_propagation(
            args.result_dir, magnitudes["hidden_state_l2_all_positions"]
        ),
    }
    out_dir = args.result_dir / "analysis"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "position_sensitivity.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
