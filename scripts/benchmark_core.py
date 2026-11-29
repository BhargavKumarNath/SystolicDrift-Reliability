"""Benchmark the numerical Core kernels on SmolLM2-135M projection shapes (offline, NumPy).

Measured wall-clock time of this machine's NumPy kernels, not hardware latency and not
simulated cycles. Operands are seeded Gaussian matrices with the shapes of the v0.2 to v0.5
workloads (20 tokens per prompt; hidden 576, intermediate 1536). Every systolic case also
checks that the vectorised engine reproduces the cycle-stepped reference bit for bit.

    uv run python scripts/benchmark_core.py                     # prints a table
    uv run python scripts/benchmark_core.py --output bench.json --repeats 5

The benchmark is informational: CI runs it on a schedule and uploads the JSON without gating,
because shared-runner timings are noisy.
"""

import argparse
import json
import platform
import statistics
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from systolic_drift.accumulators import (
    HopperAccumulatorConfig,
    SequentialAccumulatorConfig,
    hopper_inspired_matmul,
    sequential_matmul,
)
from systolic_drift.experiment import package_version
from systolic_drift.formats import quantize_operand
from systolic_drift.model_metrics import top1_top2_margin, top_k_indices
from systolic_drift.simulator import SystolicArraySimulator, SystolicConfig

SHAPES = {"q_proj": (20, 576, 576), "down_proj": (20, 1536, 576)}

Kernel = Callable[[np.ndarray, np.ndarray], Any]
KERNELS: tuple[tuple[str, Kernel], ...] = (
    (
        "sequential bf16 RNE",
        lambda a, b: sequential_matmul(a, b, SequentialAccumulatorConfig("bf16")),
    ),
    (
        "sequential bf16 chunk16",
        lambda a, b: sequential_matmul(
            a, b, SequentialAccumulatorConfig("bf16", chunk_size=16)
        ),
    ),
    (
        "sequential bf16 Kahan",
        lambda a, b: sequential_matmul(
            a, b, SequentialAccumulatorConfig("bf16", compensation="kahan")
        ),
    ),
    (
        "hopper-inspired N_C=128",
        lambda a, b: hopper_inspired_matmul(
            a, b, HopperAccumulatorConfig(promotion_interval=128)
        ),
    ),
    (
        "quantize MXFP4 (A and B)",
        lambda a, b: (
            quantize_operand(a, "mxfp4", axis=1),
            quantize_operand(b, "mxfp4", axis=0),
        ),
    ),
    (
        "quantize NVFP4 (A and B)",
        lambda a, b: (
            quantize_operand(a, "nvfp4", axis=1),
            quantize_operand(b, "nvfp4", axis=0),
        ),
    ),
    ("fp64 BLAS matmul", lambda a, b: a.astype(np.float64) @ b.astype(np.float64)),
)


def _time(fn: Callable[[], Any], repeats: int) -> dict[str, float]:
    fn()  # warm-up
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t0)
    return {
        "median_ms": statistics.median(samples) * 1e3,
        "min_ms": min(samples) * 1e3,
        "repeats": repeats,
    }


def run(repeats: int, cycle_repeats: int) -> dict[str, Any]:
    rng = np.random.default_rng(0)
    cases: list[dict[str, Any]] = []
    for shape_name, (m, k, n) in SHAPES.items():
        a = rng.standard_normal((m, k)).astype(np.float32)
        b = (rng.standard_normal((k, n)) / np.sqrt(k)).astype(np.float32)
        macs = m * k * n
        for df in ("weight_stationary", "output_stationary"):
            cfg = SystolicConfig(16, 16, df, "M-N-K", "bf16", "bf16")
            vec = SystolicArraySimulator(cfg, engine="vectorized")
            cyc = SystolicArraySimulator(cfg, engine="cycle")
            rv, rc = vec.matmul(a, b), cyc.matmul(a, b)
            parity = bool(
                np.array_equal(rv.output.view(np.uint32), rc.output.view(np.uint32))
                and rv.stats == rc.stats
            )
            for engine, sim, reps in (
                ("vectorized", vec, repeats),
                ("cycle", cyc, cycle_repeats),
            ):
                cases.append(
                    {
                        "kernel": f"systolic {df} bf16/bf16 16x16",
                        "engine": engine,
                        "shape": shape_name,
                        "mkn": [m, k, n],
                        "bitwise_parity_with_cycle_engine": parity,
                        **_time(lambda s=sim, x=a, y=b: s.matmul(x, y), reps),
                    }
                )
        for label, kernel in KERNELS:
            cases.append(
                {
                    "kernel": label,
                    "engine": "numpy",
                    "shape": shape_name,
                    "mkn": [m, k, n],
                    **_time(lambda f=kernel, x=a, y=b: f(x, y), repeats),
                }
            )
        for c in cases:
            if c["shape"] == shape_name and "ns_per_mac" not in c:
                c["ns_per_mac"] = c["median_ms"] * 1e6 / macs
    logits = rng.standard_normal((80, 49152)).astype(np.float32)
    for label, fn in (
        ("top-5 selection (80 x 49152 logits)", lambda: top_k_indices(logits, 5)),
        ("top-1/top-2 margin (80 x 49152 logits)", lambda: top1_top2_margin(logits)),
        ("full stable argsort (pre-v1.0 top-k)", lambda: np.argsort(-logits, axis=1, kind="stable")),
    ):  # fmt: skip
        cases.append(
            {
                "kernel": label,
                "engine": "numpy",
                "shape": "logits",
                **_time(fn, repeats),
            }
        )
    return {
        "systolic_drift_version": package_version(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "numpy": np.__version__,
        "quantity": "measured wall-clock time of NumPy kernels on this machine",
        "cases": cases,
    }


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument(
        "--cycle-repeats", type=int, default=1, help="repeats for the slow cycle engine"
    )
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args()
    if args.repeats < 1 or args.cycle_repeats < 1:
        p.error("--repeats and --cycle-repeats must be >= 1")
    result = run(args.repeats, args.cycle_repeats)
    print(
        f"{'kernel':<42} {'engine':<11} {'shape':<10} {'median ms':>10} {'ns/MAC':>8}"
    )
    for c in result["cases"]:
        nspm = f"{c['ns_per_mac']:.2f}" if "ns_per_mac" in c else ""
        print(
            f"{c['kernel']:<42} {c['engine']:<11} {c['shape']:<10} {c['median_ms']:>10.1f} {nspm:>8}"
        )
    bad = [
        c for c in result["cases"] if c.get("bitwise_parity_with_cycle_engine") is False
    ]
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.output}")
    if bad:
        print(f"PARITY FAILURE in {len(bad)} systolic cases")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
