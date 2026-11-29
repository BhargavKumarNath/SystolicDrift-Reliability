"""Analytical and cross-validation tests for the v0.4 accumulator models and the emulator."""

import numpy as np
import pytest

from systolic_drift import SystolicArraySimulator, SystolicConfig
from systolic_drift.accumulators import (
    HopperAccumulatorConfig,
    SequentialAccumulatorConfig,
    fp64_matmul,
    hopper_inspired_matmul,
    sequential_matmul,
    stochastic_round_to_bf16,
)
from systolic_drift.dtypes import quantize_tensor, round_to_bf16
from systolic_drift.emulator import (
    EmulatorConfig,
    FP64AccumulatorConfig,
    MatmulEmulator,
    config_summary,
)
from systolic_drift.formats import quantize_operand


def _fp8_operands(
    m: int, k: int, n: int, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = quantize_tensor(rng.standard_normal((m, k)).astype(np.float32), "fp8_e4m3")
    b = quantize_tensor(rng.standard_normal((k, n)).astype(np.float32), "fp8_e4m3")
    return a, b


class TestHopperInspired:
    def test_wide_bits_equal_exact_sum_rounded_once(self) -> None:
        a, b = _fp8_operands(5, 300, 7)
        cfg = HopperAccumulatorConfig(
            product_bits=52, accumulator_bits=52, promotion_interval=None
        )
        out = hopper_inspired_matmul(a, b, cfg).output
        exact = a.astype(np.float64) @ b.astype(
            np.float64
        )  # exact: few-bit FP8 products
        np.testing.assert_array_equal(out, exact.astype(np.float32).astype(np.float64))

    @pytest.mark.parametrize(
        ("small", "mode", "expected"),
        [
            (
                2.0**-14,
                "toward_zero",
                1.0,
            ),  # below the 14-bit grid 2^-13 of the max product
            (2.0**-13, "toward_zero", 1.0 + 2.0**-13),  # on the grid: kept
            (-(2.0**-14), "toward_zero", 1.0),  # truncated toward zero
            (
                -(2.0**-14),
                "floor",
                1.0 - 2.0**-13,
            ),  # arithmetic shift rounds toward -inf
        ],
    )
    def test_product_alignment_truncation(
        self, small: float, mode: str, expected: float
    ) -> None:
        a = np.array([[1.0, 1.0]])
        b = np.array([[1.0], [small]])
        cfg = HopperAccumulatorConfig(truncation=mode)  # type: ignore[arg-type]
        assert hopper_inspired_matmul(a, b, cfg).output[0, 0] == expected

    def test_accumulator_truncation_and_promotion_recovery(self) -> None:
        # One product per group: each is aligned only to itself, so nothing is lost at step 2,
        # but the 14-bit accumulator cannot hold 1 + 2^-14. Promoting after every product moves
        # the partial sums into FP32 where 1 + 2^-14 is exact.
        a = np.array([[1.0, 1.0]])
        b = np.array([[1.0], [2.0**-14]])
        no_promo = HopperAccumulatorConfig(group_size=1, promotion_interval=None)
        promo = HopperAccumulatorConfig(group_size=1, promotion_interval=1)
        assert hopper_inspired_matmul(a, b, no_promo).output[0, 0] == 1.0
        assert hopper_inspired_matmul(a, b, promo).output[0, 0] == 1.0 + 2.0**-14

    def test_align_accumulator(self) -> None:
        # acc = 1 after group 1; group 2 holds 2^-13 only. Aligned with the accumulator, the
        # product falls below 1's 14-bit grid... it is exactly on it (2^-13), so use 2^-14 + 2^-15
        # which survives its own alignment but not alignment against acc.
        a = np.array([[1.0, 1.0, 1.0]])
        b = np.array([[1.0], [2.0**-14], [2.0**-15]])
        base = {"group_size": 1, "accumulator_bits": 30, "promotion_interval": None}
        indep = HopperAccumulatorConfig(**base, align_accumulator=False)  # type: ignore[arg-type]
        joint = HopperAccumulatorConfig(**base, align_accumulator=True)  # type: ignore[arg-type]
        assert (
            hopper_inspired_matmul(a, b, indep).output[0, 0] == 1 + 2.0**-14 + 2.0**-15
        )
        assert hopper_inspired_matmul(a, b, joint).output[0, 0] == 1.0

    def test_promotion_reduces_error_at_long_k(self) -> None:
        a, b = _fp8_operands(8, 4096, 8, seed=1)
        exact = a.astype(np.float64) @ b.astype(np.float64)
        errs = {}
        for nc in (32, 128, None):
            out = hopper_inspired_matmul(
                a, b, HopperAccumulatorConfig(promotion_interval=nc)
            ).output
            errs[nc] = np.linalg.norm(out - exact) / np.linalg.norm(exact)
        assert errs[32] < errs[128] < errs[None]
        assert errs[None] > 1e-3  # 14-bit accumulation over K=4096 is visibly lossy

    def test_stats_and_short_interval(self) -> None:
        a, b = _fp8_operands(2, 100, 3)
        res = hopper_inspired_matmul(
            a, b, HopperAccumulatorConfig(promotion_interval=16)
        )
        assert res.stats["effective_group_size"] == 16
        assert res.stats["promotions"] == 2 * 3 * 7  # ceil(100 / 16)
        assert res.stats["num_macs"] == 2 * 100 * 3
        inf = hopper_inspired_matmul(
            a, b, HopperAccumulatorConfig(promotion_interval=None)
        )
        assert inf.stats["promotions"] == 6 and inf.stats["effective_group_size"] == 32

    def test_zero_columns_and_determinism(self) -> None:
        a, b = _fp8_operands(3, 64, 4)
        b[:, 1] = 0
        cfg = HopperAccumulatorConfig()
        r1 = hopper_inspired_matmul(a, b, cfg).output
        assert np.all(r1[:, 1] == 0)
        np.testing.assert_array_equal(r1, hopper_inspired_matmul(a, b, cfg).output)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"promotion_interval": 48},
            {"product_bits": 0},
            {"group_size": 0},
            {"truncation": "nearest"},
            {"promotion_interval": 0},
            {"accumulator_bits": 60},
        ],
    )
    def test_invalid(self, kwargs: dict) -> None:
        with pytest.raises(ValueError):
            HopperAccumulatorConfig(**kwargs).validate()

    def test_invalid_operands(self) -> None:
        cfg = HopperAccumulatorConfig()
        with pytest.raises(ValueError, match="Incompatible"):
            hopper_inspired_matmul(np.ones((2, 3)), np.ones((4, 2)), cfg)
        with pytest.raises(ValueError, match="finite"):
            hopper_inspired_matmul(np.full((1, 1), np.nan), np.ones((1, 1)), cfg)


def _bf16_operands(
    m: int, k: int, n: int, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = round_to_bf16(rng.standard_normal((m, k)).astype(np.float32))
    b = round_to_bf16(rng.standard_normal((k, n)).astype(np.float32))
    return a, b


class TestSequential:
    @pytest.mark.parametrize("acc", ["bf16", "fp16", "fp32"])
    def test_rne_matches_systolic_output_stationary(self, acc: str) -> None:
        a, b = _bf16_operands(5, 37, 6)
        sim = SystolicArraySimulator(
            SystolicConfig(4, 4, "output_stationary", "M-N-K", "fp32", acc)
        ).matmul(a, b)
        seq = sequential_matmul(a, b, SequentialAccumulatorConfig(acc_dtype=acc))
        np.testing.assert_array_equal(seq.output, sim.output.astype(np.float64))

    def test_chunked_matches_systolic_chunked(self) -> None:
        a, b = _bf16_operands(5, 37, 6, seed=1)
        sim = SystolicArraySimulator(
            SystolicConfig(4, 4, "output_stationary", "K-M-N", "fp32", "bf16")
        ).matmul(a, b)
        seq = sequential_matmul(
            a, b, SequentialAccumulatorConfig(acc_dtype="bf16", chunk_size=4)
        )
        np.testing.assert_array_equal(seq.output, sim.output.astype(np.float64))
        assert seq.stats["chunks_per_output"] == 10

    def test_kahan_recovers_stagnation(self) -> None:
        # 1024 copies of 0.01 (as bf16): plain bf16 accumulation stalls once the running sum's
        # half-ULP exceeds 0.01; Kahan carries the lost low bits.
        k = 1024
        a = np.ones((1, k), dtype=np.float32)
        b = np.full((k, 1), round_to_bf16(np.float32(0.01)), dtype=np.float32)
        exact = float(b.astype(np.float64).sum())
        plain = sequential_matmul(a, b, SequentialAccumulatorConfig()).output[0, 0]
        kahan = sequential_matmul(
            a, b, SequentialAccumulatorConfig(compensation="kahan")
        )
        err_plain = abs(plain - exact) / exact
        err_kahan = abs(kahan.output[0, 0] - exact) / exact
        assert err_plain > 0.1
        assert err_kahan < 1e-2
        assert kahan.stats["adds_per_mac"] == 4
        assert kahan.stats["extra_accumulator_registers_per_output"] == 1

    def test_stochastic_rounding_probability_and_identity(self) -> None:
        rng = np.random.default_rng(0)
        # 1 + 2^-9 is a quarter of the way from 1 to the next BF16 value (1 + 2^-7).
        x = np.full(40000, 1 + 2.0**-9, dtype=np.float32)
        r = stochastic_round_to_bf16(x, rng)
        assert set(np.unique(r).tolist()) == {1.0, 1 + 2.0**-7}
        assert abs(np.mean(r == 1 + 2.0**-7) - 0.25) < 0.01
        exact_bf16 = round_to_bf16(np.linspace(-3, 3, 101).astype(np.float32))
        np.testing.assert_array_equal(
            stochastic_round_to_bf16(exact_bf16, rng), exact_bf16
        )
        special = np.array([np.inf, -np.inf, np.nan], dtype=np.float32)
        out = stochastic_round_to_bf16(special, rng)
        assert np.isposinf(out[0]) and np.isneginf(out[1]) and np.isnan(out[2])

    def test_stochastic_deterministic_per_seed_and_less_biased(self) -> None:
        k = 1024
        a = np.ones((1, k), dtype=np.float32)
        b = np.full((k, 1), round_to_bf16(np.float32(0.01)), dtype=np.float32)
        exact = float(b.astype(np.float64).sum())
        cfg0 = SequentialAccumulatorConfig(rounding="stochastic", seed=0)
        r0 = sequential_matmul(a, b, cfg0)
        np.testing.assert_array_equal(r0.output, sequential_matmul(a, b, cfg0).output)
        r1 = sequential_matmul(
            a, b, SequentialAccumulatorConfig(rounding="stochastic", seed=1)
        )
        assert r0.output[0, 0] != r1.output[0, 0]
        assert abs(r0.output[0, 0] - exact) / exact < 0.05
        assert r0.stats["random_bits"] == 16 * 2 * k

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"acc_dtype": "fp64"},
            {"acc_dtype": "fp16", "rounding": "stochastic"},
            {"rounding": "up"},
            {"compensation": "neumaier"},
            {"chunk_size": 0},
            {"acc_dtype": "int8"},
        ],
    )
    def test_invalid(self, kwargs: dict) -> None:
        with pytest.raises(ValueError):
            SequentialAccumulatorConfig(**kwargs).validate()


class TestEmulator:
    def test_fp32_fp64_is_plain_matmul(self) -> None:
        rng = np.random.default_rng(0)
        a = rng.standard_normal((4, 64)).astype(np.float32)
        b = rng.standard_normal((64, 5)).astype(np.float32)
        emu = MatmulEmulator(EmulatorConfig("fp32"))
        out = emu.matmul(a, b).output
        np.testing.assert_array_equal(out, fp64_matmul(a, b).output)
        np.testing.assert_array_equal(out, emu.quantized_reference(a, b))

    def test_bf16_via_systolic_equals_v01_simulator(self) -> None:
        rng = np.random.default_rng(1)
        a = rng.standard_normal((6, 40)).astype(np.float32)
        b = rng.standard_normal((40, 7)).astype(np.float32)
        acc = SystolicConfig(4, 4, "weight_stationary", "M-N-K", "fp32", "bf16")
        emu = MatmulEmulator(EmulatorConfig("bf16", acc))
        direct = SystolicArraySimulator(
            SystolicConfig(4, 4, "weight_stationary", "M-N-K", "bf16", "bf16")
        ).matmul(a, b)
        res = emu.matmul(a, b)
        np.testing.assert_array_equal(res.output, direct.output.astype(np.float64))
        assert res.stats["total_cycles"] == direct.stats.total_cycles

    @pytest.mark.parametrize("fmt", ["mxfp4", "mxfp8_e4m3", "nvfp4", "fp8_e4m3_tensor"])
    def test_quantized_reference_is_dequantised_product(self, fmt: str) -> None:
        rng = np.random.default_rng(2)
        a = rng.standard_normal((4, 64)).astype(np.float32)
        b = (rng.standard_normal((64, 32)) * 0.1).astype(np.float32)
        emu = MatmulEmulator(EmulatorConfig(fmt))
        qa = quantize_operand(a, fmt, axis=1)
        qb = quantize_operand(b, fmt, axis=0)
        ref = qa.dequantized() @ qb.dequantized()
        np.testing.assert_allclose(
            emu.quantized_reference(a, b), ref, rtol=1e-12, atol=1e-15
        )
        np.testing.assert_array_equal(
            emu.matmul(a, b).output, emu.quantized_reference(a, b)
        )

    def test_scaled_output_rounded_to_fp32_for_fp32_accumulators(self) -> None:
        rng = np.random.default_rng(3)
        a = rng.standard_normal((3, 64)).astype(np.float32)
        b = rng.standard_normal((64, 4)).astype(np.float32)
        emu = MatmulEmulator(
            EmulatorConfig(
                "fp8_e4m3_tensor", HopperAccumulatorConfig(promotion_interval=None)
            )
        )
        out = emu.matmul(a, b).output
        np.testing.assert_array_equal(out, out.astype(np.float32).astype(np.float64))
        rel = np.linalg.norm(out - a.astype(np.float64) @ b) / np.linalg.norm(a @ b)
        assert rel < 0.1

    def test_mixed_formats_and_2d(self) -> None:
        cfg = EmulatorConfig("mxfp8_e4m3", weight_format="nvfp4", weight_block_2d=True)
        emu = MatmulEmulator(cfg)
        rng = np.random.default_rng(4)
        res = emu.matmul(
            rng.standard_normal((2, 32)).astype(np.float32),
            rng.standard_normal((32, 16)).astype(np.float32),
        )
        assert res.stats["activation_format"] == "mxfp8_e4m3"
        assert res.stats["weight_format"] == "nvfp4"
        assert config_summary(cfg)["operands"] == "A mxfp8_e4m3 / W nvfp4 2D"

    @pytest.mark.parametrize(
        "cfg",
        [
            EmulatorConfig("int4"),
            EmulatorConfig("mxfp4", weight_block_2d=True),
            EmulatorConfig(
                "bf16", SystolicConfig(input_dtype="bf16", acc_dtype="bf16")
            ),
            EmulatorConfig("bf16", HopperAccumulatorConfig(group_size=0)),
        ],
    )
    def test_invalid_configs(self, cfg: EmulatorConfig) -> None:
        with pytest.raises(ValueError):
            MatmulEmulator(cfg)

    def test_invalid_accumulator_type(self) -> None:
        with pytest.raises(TypeError):
            MatmulEmulator(EmulatorConfig("bf16", "fp64"))  # type: ignore[arg-type]

    def test_summaries(self) -> None:
        assert config_summary(EmulatorConfig("nvfp4"))["accumulator"] == "fp64"
        s = config_summary(
            EmulatorConfig(
                "fp8_e4m3_tensor", HopperAccumulatorConfig(promotion_interval=None)
            )
        )
        assert "N_C=inf" in s["reduction"]
        assert config_summary(SystolicConfig())["array"] == "8x8"
        _ = FP64AccumulatorConfig()
