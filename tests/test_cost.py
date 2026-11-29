"""Analytical cost model (v0.5 Core): hand-derived counts and consistency with the emulators."""

import numpy as np
import pytest

from systolic_drift import SystolicConfig
from systolic_drift.accumulators import (
    HopperAccumulatorConfig,
    SequentialAccumulatorConfig,
    hopper_inspired_matmul,
    sequential_matmul,
)
from systolic_drift.cost import matmul_cost, operand_storage_bits
from systolic_drift.emulator import EmulatorConfig, FP64AccumulatorConfig


class TestOperandStorage:
    def test_elementwise(self) -> None:
        assert operand_storage_bits("bf16", 3, 5, axis=1) == 3 * 5 * 16
        assert operand_storage_bits("fp32", 2, 2, axis=0) == 128
        assert operand_storage_bits("fp8_e4m3", 4, 4, axis=1) == 128

    def test_per_tensor_fp8_adds_one_scale(self) -> None:
        assert operand_storage_bits("fp8_e4m3_tensor", 4, 4, axis=1) == 128 + 32

    def test_mx_one_e8m0_scale_per_32_along_k(self) -> None:
        # (K=64, N=3) weight, blocks along axis 0: 2 blocks per column, 3 columns.
        assert operand_storage_bits("mxfp4", 64, 3, axis=0) == 64 * 3 * 4 + 8 * 2 * 3
        # MXFP4 is 4.25 bits per element at full blocks.
        assert operand_storage_bits("mxfp4", 1, 320, axis=1) / 320 == 4.25
        # A partial last block still stores a scale: K = 33 needs 2 scales per row.
        assert operand_storage_bits("mxfp8_e4m3", 2, 33, axis=1) == 2 * 33 * 8 + 8 * 4

    def test_nvfp4_1d_and_2d(self) -> None:
        assert (
            operand_storage_bits("nvfp4", 32, 16, axis=0) == 32 * 16 * 4 + 8 * 32 + 32
        )
        # 16x16 blocks: (32 x 16) has 2 blocks.
        assert (
            operand_storage_bits("nvfp4", 32, 16, axis=0, block_2d=True)
            == 32 * 16 * 4 + 8 * 2 + 32
        )

    def test_invalid(self) -> None:
        with pytest.raises(ValueError, match="Unknown operand format"):
            operand_storage_bits("int8", 2, 2, axis=0)
        with pytest.raises(ValueError, match="axis"):
            operand_storage_bits("bf16", 2, 2, axis=2)
        with pytest.raises(ValueError, match="block_2d"):
            operand_storage_bits("mxfp4", 2, 2, axis=0, block_2d=True)
        with pytest.raises(ValueError, match="rows"):
            operand_storage_bits("bf16", 0, 2, axis=0)


def _seq(**kw: object) -> EmulatorConfig:
    return EmulatorConfig("bf16", SequentialAccumulatorConfig(**kw))  # type: ignore[arg-type]


class TestAccumulatorCost:
    M, K, N = 3, 64, 5

    def _cost(self, cfg: EmulatorConfig):  # type: ignore[no-untyped-def]
        return matmul_cost(cfg, self.M, self.K, self.N)

    def test_bf16_sequential(self) -> None:
        c = self._cost(_seq(acc_dtype="bf16"))
        outs = self.M * self.N
        assert c.num_macs == self.M * self.K * self.N
        assert c.acc_adds == self.K * outs
        assert c.acc_add_bits == 8 * self.K * outs
        assert c.acc_state_bits_per_output == 16
        assert c.random_bits == 0 and c.promotion_fp32_adds == 0
        assert c.activation_storage_bits == self.M * self.K * 16
        assert c.weight_storage_bits == self.K * self.N * 16

    def test_fp32_kahan_chunked(self) -> None:
        outs = self.M * self.N
        fp32 = self._cost(_seq(acc_dtype="fp32"))
        assert fp32.acc_add_bits == 24 * self.K * outs
        assert fp32.acc_state_bits_per_output == 32
        kahan = self._cost(_seq(acc_dtype="bf16", compensation="kahan"))
        assert kahan.acc_adds == 4 * self.K * outs
        assert kahan.acc_add_bits == 32 * self.K * outs
        assert kahan.acc_state_bits_per_output == 32
        chunk = self._cost(_seq(acc_dtype="bf16", chunk_size=16))
        assert chunk.acc_adds == (self.K + 4) * outs  # 4 chunk partials summed
        assert chunk.acc_state_bits_per_output == 32  # partial + running total
        # Under the linear-width proxy Kahan in BF16 costs more adder bits than FP32.
        assert kahan.acc_add_bits > fp32.acc_add_bits > chunk.acc_add_bits

    def test_chunk_not_smaller_than_k_is_sequential(self) -> None:
        assert self._cost(_seq(chunk_size=64)) == self._cost(_seq())

    def test_stochastic_random_bits_match_emulator(self) -> None:
        rng = np.random.default_rng(0)
        a = rng.standard_normal((self.M, self.K)).astype(np.float32)
        b = rng.standard_normal((self.K, self.N)).astype(np.float32)
        for kw in (
            {"rounding": "stochastic"},
            {"rounding": "stochastic", "chunk_size": 16},
            {"rounding": "stochastic", "compensation": "kahan", "chunk_size": 16},
        ):
            acc = SequentialAccumulatorConfig("bf16", **kw)  # type: ignore[arg-type]
            res = sequential_matmul(a, b, acc)
            c = self._cost(EmulatorConfig("bf16", acc))
            assert c.random_bits == res.stats["random_bits"], kw

    @pytest.mark.parametrize("nc", [16, 32, 64, None])
    def test_hopper_promotions_match_emulator(self, nc: int | None) -> None:
        rng = np.random.default_rng(1)
        k = 100  # partial last group and partial last promotion interval
        a = rng.standard_normal((self.M, k))
        b = rng.standard_normal((k, self.N))
        acc = HopperAccumulatorConfig(promotion_interval=nc)
        res = hopper_inspired_matmul(a, b, acc)
        c = matmul_cost(EmulatorConfig("fp8_e4m3_tensor", acc), self.M, k, self.N)
        assert c.promotion_fp32_adds == res.stats["promotion_fp32_adds"]
        groups = res.stats["alignment_groups"] // (self.M * self.N)
        per_out = (k - groups) * 14 + groups * 14 + (c.promotion_fp32_adds // 15) * 24
        assert c.acc_add_bits == per_out * self.M * self.N
        assert c.acc_state_bits_per_output == 14 + 32

    def test_fp64_reference(self) -> None:
        c = self._cost(EmulatorConfig("mxfp4", FP64AccumulatorConfig()))
        assert c.acc_add_bits == 53 * self.K * self.M * self.N
        assert c.acc_state_bits_per_output == 64
        assert c.weight_storage_bits == self.K * self.N * 4 + 8 * 2 * self.N

    def test_weight_format_only_changes_weight_storage(self) -> None:
        a = matmul_cost(
            EmulatorConfig("bf16", FP64AccumulatorConfig(), weight_format="mxfp4"),
            4,
            64,
            8,
        )
        b = matmul_cost(
            EmulatorConfig("bf16", FP64AccumulatorConfig(), weight_format="mxfp8_e4m3"),
            4,
            64,
            8,
        )
        assert a.activation_storage_bits == b.activation_storage_bits == 4 * 64 * 16
        assert a.acc_add_bits == b.acc_add_bits
        assert a.weight_storage_bits < b.weight_storage_bits

    def test_invalid(self) -> None:
        with pytest.raises(TypeError, match="EmulatorConfig"):
            matmul_cost(SystolicConfig(), 1, 1, 1)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="k must be"):
            matmul_cost(_seq(), 1, 0, 1)
        with pytest.raises(ValueError, match="Unsupported operand format"):
            matmul_cost(EmulatorConfig("int4"), 1, 1, 1)
