"""2D systolic array simulator for weight-stationary and output-stationary dataflows.

Two engines compute the same arithmetic (v1.0)
----------------------------------------------
``engine="cycle"`` is the reference model: it steps the PE grid cycle by cycle, moving operands
and partial sums between registers, and counts cycles while it runs. It is slow because every
cycle is a Python-level step over an ``(R, C)`` grid (about 3 s for a ``(20, 1536) @ (1536, 576)``
projection on an M1).

``engine="vectorized"`` (the default) evaluates the identical sequence of roundings without
stepping cycles. Per output element the cycle-stepped grid performs:

* weight-stationary (every loop order) and output-stationary ``K-M-N`` / ``K-N-M``: a sequential
  sum over each K tile, ``s = cast(s + cast(a_k * b_k))`` from ``s = +0`` in ascending ``k``
  (``s = cast(s + a_k * b_k)`` in float64 when ``fma=True``), followed by
  ``c = cast(c + s)`` over the K tiles in ascending order;
* output-stationary ``M-N-K``: one sequential sum over the whole of K with no per-tile rounding.

Pipeline bubbles multiply two zero registers, and an accumulator that already holds a rounded
value is unchanged by ``cast(acc + 0)``, so the bubbles cannot alter a value. Zero-padded PEs only
produce discarded outputs. The vectorised engine applies the same element-wise operations, in the
same order and work dtype, to all outputs at once. The cycle counters are closed-form functions
of the tile schedule (the cycle engine increments them by the same per-tile amounts). Bitwise
equality of outputs, NaN/Inf propagation and every counter is tested against the cycle engine in
``tests/test_simulator_engines.py``.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np

from systolic_drift.dtypes import (
    get_acc_caster,
    mac_step,
    normalize_dtype_name,
    quantize_tensor,
)
from systolic_drift.tiling import (
    SUPPORTED_LOOP_ORDERS,
    generate_tile_schedule,
    infer_tile_dims,
    pad_tile_2d,
)

DataflowType = Literal["weight_stationary", "output_stationary"]
LoopOrderType = Literal["M-N-K", "K-M-N", "K-N-M"]
EngineType = Literal["vectorized", "cycle"]

SUPPORTED_ENGINES: tuple[str, ...] = ("vectorized", "cycle")
DEFAULT_ENGINE: EngineType = "vectorized"

# Upper bound on elements of the (K tiles, M rows, N) partial-sum block the vectorised engine
# holds at once (about 32 MB in float64); larger problems are processed in blocks of M rows.
_MAX_PSUM_ELEMENTS = 4_000_000


@dataclass(frozen=True)
class SystolicConfig:
    """Hardware geometry, dataflow, loop schedule, and precision configuration."""

    array_rows: int = 8
    array_cols: int = 8
    dataflow: DataflowType = "weight_stationary"
    loop_order: LoopOrderType = "M-N-K"
    input_dtype: str = "bf16"
    acc_dtype: str = "fp32"
    tile_m: int | None = None
    tile_k: int | None = None
    tile_n: int | None = None
    fma: bool = False
    quantize_inputs: bool = True


@dataclass(frozen=True)
class SimulationStats:
    """Cycle counts, tile counts, and execution metadata from one matmul run."""

    total_cycles: int
    wavefront_cycles: int
    active_cycles: int
    preload_cycles: int
    drain_cycles: int
    num_tiles: int
    num_macs: int
    weight_loads: int
    output_drains: int
    tile_shape: tuple[int, int, int]
    addition_order_tag: str


@dataclass
class SimulationResult:
    """Output matrix together with execution stats and configuration."""

    output: np.ndarray
    stats: SimulationStats
    config: SystolicConfig


class SystolicArraySimulator:
    """2D PE grid simulator for ``C = A @ B``; see the module docstring for the two engines."""

    def __init__(
        self, config: SystolicConfig, engine: EngineType = DEFAULT_ENGINE
    ) -> None:
        if config.dataflow not in ("weight_stationary", "output_stationary"):
            raise ValueError(f"Unsupported dataflow '{config.dataflow}'")
        if config.loop_order not in SUPPORTED_LOOP_ORDERS:
            raise ValueError(f"Unsupported loop_order '{config.loop_order}'")
        if engine not in SUPPORTED_ENGINES:
            raise ValueError(
                f"Unsupported engine '{engine}'; supported: {SUPPORTED_ENGINES}"
            )

        self.config = config
        self.engine: EngineType = engine
        self.input_dtype = normalize_dtype_name(config.input_dtype)
        self.acc_dtype = normalize_dtype_name(config.acc_dtype)
        self.acc_cast: Callable[[np.ndarray], np.ndarray] = get_acc_caster(
            self.acc_dtype
        )
        self.work_dtype = np.float64 if self.acc_dtype == "fp64" else np.float32
        self.tile_dims = infer_tile_dims(
            array_rows=config.array_rows,
            array_cols=config.array_cols,
            dataflow=config.dataflow,
            tile_m=config.tile_m,
            tile_k=config.tile_k,
            tile_n=config.tile_n,
        )

    def matmul(self, a: np.ndarray, b: np.ndarray) -> SimulationResult:
        """Compute C = A @ B with the configured arithmetic on the selected engine."""
        if a.ndim != 2 or b.ndim != 2:
            raise ValueError(
                f"Expected 2D matrices, got shapes {a.shape} and {b.shape}"
            )
        if a.shape[1] != b.shape[0]:
            raise ValueError(f"Incompatible shapes for matmul: {a.shape} and {b.shape}")

        if self.config.quantize_inputs:
            a_work = quantize_tensor(a, self.input_dtype).astype(
                self.work_dtype, copy=False
            )
            b_work = quantize_tensor(b, self.input_dtype).astype(
                self.work_dtype, copy=False
            )
        else:
            a_work = np.asarray(a, dtype=self.work_dtype)
            b_work = np.asarray(b, dtype=self.work_dtype)

        if self.engine == "vectorized":
            return self._run_vectorized(a_work, b_work)
        if self.config.dataflow == "weight_stationary":
            return self._run_weight_stationary(a_work, b_work)
        return self._run_output_stationary(a_work, b_work)

    # ----------------------------------------------------------------------------------------
    # Vectorised engine: same roundings, closed-form counters
    # ----------------------------------------------------------------------------------------

    def _mac(self, acc: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """``mac_step`` on broadcast operands (identical expression and work dtype)."""
        if self.config.fma:
            wide = acc.astype(np.float64) + a.astype(np.float64) * b.astype(np.float64)
            return self.acc_cast(wide)
        return self.acc_cast(acc + self.acc_cast(a * b))

    def _sequential_sum(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """``s = mac(s, a_k, b_k)`` over all of K, from +0 (output-stationary M-N-K)."""
        m_dim, k_dim = a.shape
        s = np.zeros((m_dim, b.shape[1]), dtype=self.work_dtype)
        for k in range(k_dim):
            s = self._mac(s, a[:, k, None], b[None, k, :])
        return s

    def _chunked_sum(self, a: np.ndarray, b: np.ndarray, tk: int) -> np.ndarray:
        """Per-K-tile sequential sums, then ``c = cast(c + psum)`` over tiles in K order."""
        m_dim, k_dim = a.shape
        n_dim = b.shape[1]
        nk = -(-k_dim // tk)
        pad = nk * tk - k_dim
        if pad:
            # Zero rows/columns contribute +0 products: identical to the padded PE rows.
            a = np.concatenate([a, np.zeros((m_dim, pad), dtype=a.dtype)], axis=1)
            b = np.concatenate([b, np.zeros((pad, n_dim), dtype=b.dtype)], axis=0)
        a3 = a.reshape(m_dim, nk, tk).transpose(1, 0, 2)  # (nk, M, tk)
        b3 = b.reshape(nk, tk, n_dim)  # (nk, tk, N)
        psum = np.zeros((nk, m_dim, n_dim), dtype=self.work_dtype)
        for r in range(tk):
            psum = self._mac(psum, a3[:, :, r, None], b3[:, None, r, :])
        c = np.zeros((m_dim, n_dim), dtype=self.work_dtype)
        for kt in range(nk):
            c = self.acc_cast(c + psum[kt])
        return c

    def _run_vectorized(self, a: np.ndarray, b: np.ndarray) -> SimulationResult:
        m_dim, k_dim = a.shape
        n_dim = b.shape[1]
        _, tk, _ = self.tile_dims
        sequential = (
            self.config.dataflow == "output_stationary"
            and self.config.loop_order == "M-N-K"
        )
        out = np.empty((m_dim, n_dim), dtype=self.work_dtype)
        # Every output element is computed independently, so blocking over M is exact.
        nk = -(-k_dim // tk)
        rows_per_block = max(1, _MAX_PSUM_ELEMENTS // max(1, nk * n_dim))
        for ms in range(0, m_dim, rows_per_block):
            me = min(ms + rows_per_block, m_dim)
            out[ms:me] = (
                self._sequential_sum(a[ms:me], b)
                if sequential
                else self._chunked_sum(a[ms:me], b, tk)
            )
        return SimulationResult(
            output=out,
            stats=self.schedule_stats(m_dim, k_dim, n_dim),
            config=self.config,
        )

    def schedule_stats(self, m_dim: int, k_dim: int, n_dim: int) -> SimulationStats:
        """Simulated cycle and resource counters for an ``(M, K) @ (K, N)`` matmul.

        Closed-form over the tile schedule, using the same per-tile increments as the cycle
        engine: WS tiles take ``m + R + C - 2`` cycles plus ``R`` preload cycles per weight load;
        OS tiles take ``k + R + C - 2`` cycles plus ``R`` drain cycles per output drain.
        """
        rows, cols = self.config.array_rows, self.config.array_cols
        tm, tk, tn = self.tile_dims
        ws = self.config.dataflow == "weight_stationary"
        keep_os = (not ws) and self.config.loop_order == "M-N-K"
        wavefront = active = preload = drain = tiles = loads = drains = 0
        prev_kn: tuple[int, int] | None = None
        for tile in generate_tile_schedule(
            m_dim, k_dim, n_dim, tm, tk, tn, loop_order=self.config.loop_order
        ):
            tiles += 1
            active += tile.m_size + tile.k_size + tile.n_size - 2
            if ws:
                kn = (tile.k_idx, tile.n_idx)
                if kn != prev_kn:
                    loads += 1
                    preload += rows
                    prev_kn = kn
                wavefront += tile.m_size + rows + cols - 2
            else:
                wavefront += tile.k_size + rows + cols - 2
                if tile.is_last_k or not keep_os:
                    drains += 1
                    drain += rows
        if ws:
            tag = f"ws_chunked_k{tk}"
        else:
            tag = "os_seq_k" if keep_os else f"os_chunked_k{tk}"
        return SimulationStats(
            total_cycles=(preload + wavefront) if ws else (wavefront + drain),
            wavefront_cycles=wavefront,
            active_cycles=active,
            preload_cycles=preload,
            drain_cycles=drain,
            num_tiles=tiles,
            num_macs=m_dim * k_dim * n_dim,
            weight_loads=loads,
            output_drains=drains,
            tile_shape=self.tile_dims,
            addition_order_tag=tag,
        )

    # ----------------------------------------------------------------------------------------
    # Cycle engine (reference)
    # ----------------------------------------------------------------------------------------

    def _run_weight_stationary(self, a: np.ndarray, b: np.ndarray) -> SimulationResult:
        m_dim, k_dim = a.shape
        _, n_dim = b.shape
        rows = self.config.array_rows
        tm, tk, tn = self.tile_dims

        c_acc = np.zeros((m_dim, n_dim), dtype=self.work_dtype)

        wavefront_cycles = 0
        active_cycles = 0
        preload_cycles = 0
        num_tiles = 0
        weight_loads = 0
        prev_kn: tuple[int, int] | None = None

        for tile in generate_tile_schedule(
            m_dim, k_dim, n_dim, tm, tk, tn, loop_order=self.config.loop_order
        ):
            kn_key = (tile.k_idx, tile.n_idx)
            if kn_key != prev_kn:
                weight_loads += 1
                preload_cycles += rows
                prev_kn = kn_key

            a_tile = a[tile.m_start : tile.m_end, tile.k_start : tile.k_end]
            b_tile = b[tile.k_start : tile.k_end, tile.n_start : tile.n_end]

            tile_psum, wf_cyc, act_cyc = self._step_ws_tile(a_tile, b_tile)
            wavefront_cycles += wf_cyc
            active_cycles += act_cyc
            num_tiles += 1

            c_slice = c_acc[tile.m_start : tile.m_end, tile.n_start : tile.n_end]
            c_acc[tile.m_start : tile.m_end, tile.n_start : tile.n_end] = self.acc_cast(
                c_slice + tile_psum
            )

        stats = SimulationStats(
            total_cycles=preload_cycles + wavefront_cycles,
            wavefront_cycles=wavefront_cycles,
            active_cycles=active_cycles,
            preload_cycles=preload_cycles,
            drain_cycles=0,
            num_tiles=num_tiles,
            num_macs=m_dim * k_dim * n_dim,
            weight_loads=weight_loads,
            output_drains=0,
            tile_shape=self.tile_dims,
            addition_order_tag=f"ws_chunked_k{tk}",
        )
        return SimulationResult(output=c_acc, stats=stats, config=self.config)

    def _run_output_stationary(self, a: np.ndarray, b: np.ndarray) -> SimulationResult:
        m_dim, k_dim = a.shape
        _, n_dim = b.shape
        rows, cols = self.config.array_rows, self.config.array_cols
        tm, tk, tn = self.tile_dims

        c_acc = np.zeros((m_dim, n_dim), dtype=self.work_dtype)

        wavefront_cycles = 0
        active_cycles = 0
        drain_cycles = 0
        num_tiles = 0
        output_drains = 0

        keep_stationary_across_k = self.config.loop_order == "M-N-K"
        pe_acc = np.zeros((rows, cols), dtype=self.work_dtype)

        for tile in generate_tile_schedule(
            m_dim, k_dim, n_dim, tm, tk, tn, loop_order=self.config.loop_order
        ):
            a_tile = a[tile.m_start : tile.m_end, tile.k_start : tile.k_end]
            b_tile = b[tile.k_start : tile.k_end, tile.n_start : tile.n_end]

            if keep_stationary_across_k:
                if tile.is_first_k:
                    pe_acc.fill(0)
                pe_acc, wf_cyc, act_cyc = self._step_os_tile(a_tile, b_tile, pe_acc)
                wavefront_cycles += wf_cyc
                active_cycles += act_cyc
                num_tiles += 1

                if tile.is_last_k:
                    c_acc[tile.m_start : tile.m_end, tile.n_start : tile.n_end] = (
                        pe_acc[: tile.m_size, : tile.n_size]
                    )
                    output_drains += 1
                    drain_cycles += rows
            else:
                pe_acc.fill(0)
                pe_acc, wf_cyc, act_cyc = self._step_os_tile(a_tile, b_tile, pe_acc)
                wavefront_cycles += wf_cyc
                active_cycles += act_cyc
                num_tiles += 1

                tile_psum = pe_acc[: tile.m_size, : tile.n_size]
                c_slice = c_acc[tile.m_start : tile.m_end, tile.n_start : tile.n_end]
                c_acc[tile.m_start : tile.m_end, tile.n_start : tile.n_end] = (
                    self.acc_cast(c_slice + tile_psum)
                )
                output_drains += 1
                drain_cycles += rows

        order_tag = "os_seq_k" if keep_stationary_across_k else f"os_chunked_k{tk}"
        stats = SimulationStats(
            total_cycles=wavefront_cycles + drain_cycles,
            wavefront_cycles=wavefront_cycles,
            active_cycles=active_cycles,
            preload_cycles=0,
            drain_cycles=drain_cycles,
            num_tiles=num_tiles,
            num_macs=m_dim * k_dim * n_dim,
            weight_loads=0,
            output_drains=output_drains,
            tile_shape=self.tile_dims,
            addition_order_tag=order_tag,
        )
        return SimulationResult(output=c_acc, stats=stats, config=self.config)

    def _step_ws_tile(
        self, a_tile: np.ndarray, b_tile: np.ndarray
    ) -> tuple[np.ndarray, int, int]:
        """Execute one Weight-Stationary tile cycle-by-cycle on the (R, C) PE grid."""
        m_t, k_t = a_tile.shape
        _, n_t = b_tile.shape
        rows, cols = self.config.array_rows, self.config.array_cols
        fma = self.config.fma
        acc_cast = self.acc_cast

        w_grid = pad_tile_2d(b_tile, rows, cols, dtype=self.work_dtype)
        a_pad = pad_tile_2d(a_tile, m_t, rows, dtype=self.work_dtype)

        sched_len = m_t + rows - 1
        a_sched = np.zeros((sched_len, rows), dtype=self.work_dtype)
        for r in range(rows):
            a_sched[r : r + m_t, r] = a_pad[:, r]

        a_reg = np.zeros((rows, cols), dtype=self.work_dtype)
        psum_reg = np.zeros((rows, cols), dtype=self.work_dtype)
        out_sched = np.zeros((m_t + cols - 1, cols), dtype=self.work_dtype)

        total_t = m_t + rows + cols - 2
        active_cyc = m_t + k_t + n_t - 2
        last_row = rows - 1

        for t in range(total_t):
            if t < sched_len:
                a_reg[:, 0] = a_sched[t]
            else:
                a_reg[:, 0] = 0
            psum_reg[0, :] = 0

            psum_out = mac_step(psum_reg, a_reg, w_grid, acc_cast, fma=fma)

            if t >= last_row:
                out_sched[t - last_row] = psum_out[last_row]

            a_reg[:, 1:] = a_reg[:, :-1]
            psum_reg[1:, :] = psum_out[:-1, :]

        out = np.empty((m_t, n_t), dtype=self.work_dtype)
        for c in range(n_t):
            out[:, c] = out_sched[c : c + m_t, c]

        return out, total_t, active_cyc

    def _step_os_tile(
        self,
        a_tile: np.ndarray,
        b_tile: np.ndarray,
        pe_acc: np.ndarray,
    ) -> tuple[np.ndarray, int, int]:
        """Execute one Output-Stationary tile cycle-by-cycle on the (R, C) PE grid."""
        m_t, k_t = a_tile.shape
        _, n_t = b_tile.shape
        rows, cols = self.config.array_rows, self.config.array_cols
        fma = self.config.fma
        acc_cast = self.acc_cast

        a_pad = pad_tile_2d(a_tile, rows, k_t, dtype=self.work_dtype)
        b_pad = pad_tile_2d(b_tile, k_t, cols, dtype=self.work_dtype)

        sched_a_len = k_t + rows - 1
        a_sched = np.zeros((sched_a_len, rows), dtype=self.work_dtype)
        for r in range(rows):
            a_sched[r : r + k_t, r] = a_pad[r, :]

        sched_b_len = k_t + cols - 1
        b_sched = np.zeros((sched_b_len, cols), dtype=self.work_dtype)
        for c in range(cols):
            b_sched[c : c + k_t, c] = b_pad[:, c]

        a_reg = np.zeros((rows, cols), dtype=self.work_dtype)
        b_reg = np.zeros((rows, cols), dtype=self.work_dtype)

        total_t = k_t + rows + cols - 2
        active_cyc = k_t + m_t + n_t - 2

        for t in range(total_t):
            if t < sched_a_len:
                a_reg[:, 0] = a_sched[t]
            else:
                a_reg[:, 0] = 0

            if t < sched_b_len:
                b_reg[0, :] = b_sched[t]
            else:
                b_reg[0, :] = 0

            pe_acc = mac_step(pe_acc, a_reg, b_reg, acc_cast, fma=fma)

            a_reg[:, 1:] = a_reg[:, :-1]
            b_reg[1:, :] = b_reg[:-1, :]

        return pe_acc, total_t, active_cyc
