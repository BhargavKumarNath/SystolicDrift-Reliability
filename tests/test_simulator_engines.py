"""Parity of the vectorised systolic engine with the cycle-stepped reference engine (v1.0).

Equality is checked on raw bit patterns, so signed zeros and NaN payloads must also agree, and
every simulated counter must be identical.
"""

import itertools
import zlib

import numpy as np
import pytest

from systolic_drift.simulator import (
    DEFAULT_ENGINE,
    SUPPORTED_ENGINES,
    SystolicArraySimulator,
    SystolicConfig,
)
from systolic_drift.tiling import SUPPORTED_LOOP_ORDERS

DATAFLOWS = ("weight_stationary", "output_stationary")
ACC_DTYPES = ("fp64", "fp32", "fp16", "bf16")


def _bits(x: np.ndarray) -> np.ndarray:
    return x.view(np.uint64 if x.dtype == np.float64 else np.uint32)


def _run_both(cfg: SystolicConfig, a: np.ndarray, b: np.ndarray):
    ref = SystolicArraySimulator(cfg, engine="cycle").matmul(a, b)
    vec = SystolicArraySimulator(cfg, engine="vectorized").matmul(a, b)
    return ref, vec


def _assert_identical(ref, vec) -> None:
    assert ref.output.dtype == vec.output.dtype
    assert ref.output.shape == vec.output.shape
    np.testing.assert_array_equal(_bits(ref.output), _bits(vec.output))
    assert ref.stats == vec.stats


def test_default_engine_is_vectorized_and_listed():
    assert DEFAULT_ENGINE == "vectorized"
    assert set(SUPPORTED_ENGINES) == {"vectorized", "cycle"}
    assert SystolicArraySimulator(SystolicConfig()).engine == "vectorized"


def test_unknown_engine_rejected():
    with pytest.raises(ValueError, match="Unsupported engine"):
        SystolicArraySimulator(SystolicConfig(), engine="rust")  # type: ignore[arg-type]


@pytest.mark.parametrize("dataflow", DATAFLOWS)
@pytest.mark.parametrize("loop_order", SUPPORTED_LOOP_ORDERS)
@pytest.mark.parametrize("acc_dtype", ACC_DTYPES)
@pytest.mark.parametrize("fma", [False, True])
def test_parity_full_matrix(dataflow, loop_order, acc_dtype, fma):
    rng = np.random.default_rng(
        zlib.crc32(f"{dataflow}{loop_order}{acc_dtype}{fma}".encode())
    )
    # Ragged dimensions exercise partial M, K and N tiles on a 4x4 grid.
    a = rng.standard_normal((9, 23)).astype(np.float32)
    b = rng.standard_normal((23, 11)).astype(np.float32)
    cfg = SystolicConfig(4, 4, dataflow, loop_order, "bf16", acc_dtype, fma=fma)
    _assert_identical(*_run_both(cfg, a, b))


@pytest.mark.parametrize(
    "input_dtype", ["fp64", "fp32", "fp16", "bf16", "fp8_e4m3", "fp8_e5m2"]
)
@pytest.mark.parametrize("dataflow", DATAFLOWS)
def test_parity_input_dtypes(input_dtype, dataflow):
    rng = np.random.default_rng(7)
    a = rng.standard_normal((5, 37)).astype(np.float32) * 3
    b = rng.standard_normal((37, 6)).astype(np.float32)
    for acc in ACC_DTYPES:
        cfg = SystolicConfig(8, 8, dataflow, "M-N-K", input_dtype, acc)
        _assert_identical(*_run_both(cfg, a, b))


@pytest.mark.parametrize(
    "rows,cols,tiles",
    [
        (1, 1, (None, None, None)),
        (2, 3, (None, None, None)),
        (3, 2, (5, 2, 2)),
        (8, 8, (3, 5, 7)),
        (16, 16, (None, None, None)),
    ],
)
@pytest.mark.parametrize("dataflow", DATAFLOWS)
def test_parity_geometry_and_custom_tiles(rows, cols, tiles, dataflow):
    tm, tk, tn = tiles
    if dataflow == "weight_stationary" and tk is not None and tk > rows:
        tk = rows
    if dataflow == "output_stationary" and tm is not None and tm > rows:
        tm = rows
    if tn is not None and tn > cols:
        tn = cols
    rng = np.random.default_rng(rows * 100 + cols)
    a = rng.standard_normal((7, 19)).astype(np.float32)
    b = rng.standard_normal((19, 13)).astype(np.float32)
    for loop_order in SUPPORTED_LOOP_ORDERS:
        cfg = SystolicConfig(
            rows,
            cols,
            dataflow,
            loop_order,
            "bf16",
            "bf16",
            tile_m=tm,
            tile_k=tk,
            tile_n=tn,
        )
        _assert_identical(*_run_both(cfg, a, b))


@pytest.mark.parametrize("shape", [(1, 1, 1), (1, 17, 1), (17, 1, 3), (2, 64, 1)])
def test_parity_degenerate_shapes(shape):
    m, k, n = shape
    rng = np.random.default_rng(m + k + n)
    a = rng.standard_normal((m, k)).astype(np.float32)
    b = rng.standard_normal((k, n)).astype(np.float32)
    for dataflow, loop_order in itertools.product(DATAFLOWS, SUPPORTED_LOOP_ORDERS):
        cfg = SystolicConfig(4, 4, dataflow, loop_order, "fp16", "fp16")
        _assert_identical(*_run_both(cfg, a, b))


@pytest.mark.parametrize("acc_dtype", ACC_DTYPES)
@pytest.mark.parametrize("dataflow", DATAFLOWS)
@pytest.mark.parametrize("fma", [False, True])
def test_parity_special_values(acc_dtype, dataflow, fma):
    """Inf, NaN, signed zeros, subnormals and FP16-overflowing magnitudes propagate identically."""
    rng = np.random.default_rng(11)
    a = rng.standard_normal((6, 21)).astype(np.float32)
    b = rng.standard_normal((21, 7)).astype(np.float32)
    a[0, 3] = np.inf
    a[1, 4] = -np.inf
    a[2, 5] = np.nan
    a[3, :] = -0.0
    a[4, 0] = 1e-42  # float32 subnormal
    a[5, :] = 6.0e4  # FP16 overflow after accumulation
    b[7, 2] = 0.0  # inf * 0 = NaN in a real (non-padding) PE
    b[3, 1] = 0.0
    b[9, :] = -0.0
    for loop_order in SUPPORTED_LOOP_ORDERS:
        cfg = SystolicConfig(
            4,
            4,
            dataflow,
            loop_order,
            "fp32",
            acc_dtype,
            fma=fma,
            quantize_inputs=False,
        )
        with np.errstate(all="ignore"):
            ref, vec = _run_both(cfg, a, b)
        _assert_identical(ref, vec)


def test_parity_when_m_is_blocked(monkeypatch):
    """The M-row blocking used to bound memory does not change any value."""
    import systolic_drift.simulator as sim_mod

    monkeypatch.setattr(sim_mod, "_MAX_PSUM_ELEMENTS", 10)
    rng = np.random.default_rng(3)
    a = rng.standard_normal((13, 20)).astype(np.float32)
    b = rng.standard_normal((20, 5)).astype(np.float32)
    for dataflow, loop_order in itertools.product(DATAFLOWS, SUPPORTED_LOOP_ORDERS):
        cfg = SystolicConfig(4, 4, dataflow, loop_order, "bf16", "bf16")
        _assert_identical(*_run_both(cfg, a, b))


def test_schedule_stats_matches_cycle_engine_on_projection_shape():
    """Counters on a SmolLM2 q_proj-like slice (the v0.1/v0.2 workloads)."""
    rng = np.random.default_rng(0)
    a = rng.standard_normal((16, 64)).astype(np.float32)
    b = rng.standard_normal((64, 48)).astype(np.float32)
    for dataflow, loop_order in itertools.product(DATAFLOWS, SUPPORTED_LOOP_ORDERS):
        cfg = SystolicConfig(16, 16, dataflow, loop_order, "bf16", "fp32")
        ref, vec = _run_both(cfg, a, b)
        _assert_identical(ref, vec)
        sim = SystolicArraySimulator(cfg)
        assert sim.schedule_stats(16, 64, 48) == ref.stats
