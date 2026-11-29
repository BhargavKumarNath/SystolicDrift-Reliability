"""``systolic-drift simulate``: one systolic-array matmul in the numerical Core (offline).

Runs ``C = A @ B`` on the simulated PE grid with explicit operand quantisation and accumulator
rounding, and reports three separately labelled kinds of quantity:

* numerical error against FP64 references of the quantised operands (accumulation and
  reduction-order error) and of the unquantised operands (end-to-end error);
* simulated cycle and resource counts from the SystolicDrift execution model (not runtime);
* measured wall-clock time of the NumPy simulator on this machine (not hardware latency).

Operands are seeded Gaussian matrices (``--m/--k/--n``) or ``.npy`` files (``--a``/``--b``).

    systolic-drift simulate --input-dtype fp8_e4m3 --acc-dtype bf16 \\
        --dataflow weight_stationary --array-size 16x16
    systolic-drift simulate --a act.npy --b weight_t.npy --json
"""

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

NAME = "simulate"
SUMMARY = "run one matmul on the simulated systolic array (numerical Core, offline)"


def _array_size(text: str) -> tuple[int, int]:
    try:
        r, c = (int(x) for x in text.lower().split("x"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected ROWSxCOLS, got '{text}'") from exc
    if r < 1 or c < 1:
        raise argparse.ArgumentTypeError(f"array dimensions must be >= 1, got '{text}'")
    return r, c


def add_arguments(p: argparse.ArgumentParser) -> None:
    from systolic_drift.dtypes import SUPPORTED_ACC_DTYPES, SUPPORTED_INPUT_DTYPES
    from systolic_drift.simulator import SUPPORTED_ENGINES
    from systolic_drift.tiling import SUPPORTED_LOOP_ORDERS

    p.add_argument("--m", type=int, default=16, help="rows of A (synthetic operands)")
    p.add_argument(
        "--k", type=int, default=256, help="reduction length (synthetic operands)"
    )
    p.add_argument(
        "--n", type=int, default=256, help="columns of B (synthetic operands)"
    )
    p.add_argument(
        "--a", type=Path, default=None, help=".npy file with A, shape (M, K)"
    )
    p.add_argument(
        "--b", type=Path, default=None, help=".npy file with B, shape (K, N)"
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--input-dtype", choices=SUPPORTED_INPUT_DTYPES, default="bf16")
    p.add_argument("--acc-dtype", choices=SUPPORTED_ACC_DTYPES, default="fp32")
    p.add_argument(
        "--dataflow",
        choices=("weight_stationary", "output_stationary"),
        default="weight_stationary",
    )
    p.add_argument("--loop-order", choices=SUPPORTED_LOOP_ORDERS, default="M-N-K")
    p.add_argument("--array-size", type=_array_size, default=(16, 16), help="ROWSxCOLS")
    p.add_argument("--tile-m", type=int, default=None)
    p.add_argument("--tile-k", type=int, default=None)
    p.add_argument("--tile-n", type=int, default=None)
    p.add_argument(
        "--fma", action="store_true", help="fused multiply-add (one rounding)"
    )
    p.add_argument("--engine", choices=SUPPORTED_ENGINES, default="vectorized")
    p.add_argument("--json", action="store_true", help="print the result as JSON")
    p.add_argument("--output", type=Path, default=None, help="also write the JSON here")


def _operands(args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray, str]:
    if (args.a is None) != (args.b is None):
        raise ValueError("--a and --b must be given together")
    if args.a is not None:
        a = np.load(args.a, allow_pickle=False)
        b = np.load(args.b, allow_pickle=False)
        return a, b, f"files {args.a.name} @ {args.b.name}"
    for name in ("m", "k", "n"):
        if getattr(args, name) < 1:
            raise ValueError(f"--{name} must be >= 1")
    rng = np.random.default_rng(args.seed)
    a = rng.standard_normal((args.m, args.k)).astype(np.float32)
    b = (rng.standard_normal((args.k, args.n)) / np.sqrt(args.k)).astype(np.float32)
    return a, b, f"synthetic Gaussian (seed {args.seed}), B scaled by 1/sqrt(K)"


def simulate(args: argparse.Namespace) -> dict[str, Any]:
    from systolic_drift.dtypes import quantize_tensor
    from systolic_drift.metrics import compute_fp64_reference, evaluate_simulation
    from systolic_drift.simulator import SystolicArraySimulator, SystolicConfig

    a, b, source = _operands(args)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError(f"Incompatible operand shapes {a.shape} and {b.shape}")
    rows, cols = args.array_size
    cfg = SystolicConfig(
        array_rows=rows,
        array_cols=cols,
        dataflow=args.dataflow,
        loop_order=args.loop_order,
        input_dtype=args.input_dtype,
        acc_dtype=args.acc_dtype,
        tile_m=args.tile_m,
        tile_k=args.tile_k,
        tile_n=args.tile_n,
        fma=args.fma,
    )
    sim = SystolicArraySimulator(cfg, engine=args.engine)
    t0 = time.perf_counter()
    res = sim.matmul(a, b)
    wall = time.perf_counter() - t0
    ref_q = compute_fp64_reference(
        quantize_tensor(a, args.input_dtype), quantize_tensor(b, args.input_dtype)
    )
    ref_exact = compute_fp64_reference(a, b)
    acc = evaluate_simulation(res, ref_q).to_dict()
    e2e = evaluate_simulation(res, ref_exact).to_dict()
    error_keys = ("rel_l2_error", "max_abs_error", "cosine_sim", "top1p_rel_l2")
    cost_keys = (
        "total_cycles",
        "wavefront_cycles",
        "preload_cycles",
        "drain_cycles",
        "num_tiles",
        "num_macs",
        "weight_loads",
        "output_drains",
        "utilization",
        "addition_order_tag",
    )
    return {
        "operands": {
            "source": source,
            "shape_mkn": [int(a.shape[0]), int(a.shape[1]), int(b.shape[1])],
        },
        "config": {
            "array_size": f"{rows}x{cols}",
            "dataflow": args.dataflow,
            "loop_order": args.loop_order,
            "input_dtype": args.input_dtype,
            "acc_dtype": args.acc_dtype,
            "tile_shape": list(res.stats.tile_shape),
            "fma": args.fma,
            "engine": args.engine,
        },
        "numerical_error": {
            "vs_fp64_of_quantized_operands": {k: acc[k] for k in error_keys},
            "vs_fp64_of_unquantized_operands": {k: e2e[k] for k in error_keys},
            "non_finite_count": acc["non_finite_count"],
            "references": "FP64 NumPy matmul (a higher-precision reference, not exact)",
        },
        "simulated_cost": {
            **{k: acc[k] for k in cost_keys},
            "note": "SystolicDrift execution model; not measured runtime",
        },
        "measured_wall_time_s": {
            "simulator": wall,
            "note": "NumPy simulator on this machine; not hardware latency",
        },
    }


def _print_human(r: dict[str, Any]) -> None:
    c, e, s = r["config"], r["numerical_error"], r["simulated_cost"]
    m, k, n = r["operands"]["shape_mkn"]
    print(
        f"C = A @ B, (M, K, N) = ({m}, {k}, {n}); operands: {r['operands']['source']}"
    )
    print(
        f"config: {c['array_size']} {c['dataflow']} {c['loop_order']}, "
        f"inputs {c['input_dtype']}, accumulator {c['acc_dtype']}, tiles {c['tile_shape']}, "
        f"fma={c['fma']}, engine={c['engine']}"
    )
    print("numerical error (rel L2 / max abs / cosine):")
    for label, key in (
        ("  vs FP64 of quantised operands  ", "vs_fp64_of_quantized_operands"),
        ("  vs FP64 of unquantised operands", "vs_fp64_of_unquantized_operands"),
    ):
        d = e[key]
        print(
            f"{label}: {d['rel_l2_error']:.6e} / {d['max_abs_error']:.6e} / "
            f"{d['cosine_sim']:.9f}"
        )
    print(
        f"simulated cost (execution model, not runtime): {s['total_cycles']} cycles, "
        f"{s['num_tiles']} tiles, {s['num_macs']} MACs, utilisation {s['utilization']:.3f}, "
        f"order {s['addition_order_tag']}"
    )
    print(
        f"measured wall-clock (NumPy simulator, this machine): "
        f"{r['measured_wall_time_s']['simulator'] * 1e3:.1f} ms"
    )


def run(
    args: argparse.Namespace, argv: Sequence[str] | None
) -> tuple[int, Path | None]:
    try:
        result = simulate(args)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2, None
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        _print_human(result)
    return 0, None


def main(argv: Sequence[str] | None = None, prog: str | None = None) -> int:
    p = argparse.ArgumentParser(
        prog=prog, description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    add_arguments(p)
    return run(p.parse_args(argv), argv)[0]
