"""Reference-vector tests for v0.4 operand formats (OCP MX v1.0, NVFP4 per TE recipe).

Expected values are derived by hand from the specification text cited in
``systolic_drift.formats``; they are exact (bitwise) wherever the specification defines the result.
"""

import numpy as np
import pytest

from systolic_drift.formats import (
    E2M1_VALUES,
    SUPPORTED_OPERAND_FORMATS,
    decode_e2m1,
    decode_e8m0,
    encode_e2m1,
    encode_e8m0,
    quantize_operand,
    round_to_e2m1,
)


class TestE2M1:
    def test_decode_all_codes(self) -> None:
        vals = decode_e2m1(np.arange(16, dtype=np.uint8))
        expected = [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6]
        assert vals.tolist() == expected
        assert np.signbit(vals[8]) and not np.signbit(vals[0])

    def test_encode_roundtrip_all_codes(self) -> None:
        codes = np.arange(16, dtype=np.uint8)
        assert encode_e2m1(decode_e2m1(codes)).tolist() == codes.tolist()

    @pytest.mark.parametrize(
        ("x", "expected"),
        [
            (0.25, 0.0),  # tie 0 (code 000) / 0.5 (001): even code
            (0.2500001, 0.5),
            (0.75, 1.0),  # tie 0.5 (001) / 1.0 (010)
            (1.25, 1.0),  # tie 1.0 (010) / 1.5 (011)
            (1.75, 2.0),  # tie 1.5 (011) / 2.0 (100)
            (2.5, 2.0),  # tie 2 (100) / 3 (101)
            (3.5, 4.0),  # tie 3 (101) / 4 (110)
            (5.0, 4.0),  # tie 4 (110) / 6 (111)
            (5.0001, 6.0),
            (7.0, 6.0),  # saturate (OCP MX 5.3.3)
            (np.inf, 6.0),
            (-2.5, -2.0),
            (-100.0, -6.0),
            (0.1, 0.0),  # below half the min subnormal: zero
        ],
    )
    def test_round_ties_to_even_and_saturation(self, x: float, expected: float) -> None:
        assert round_to_e2m1(np.array([x]))[0] == np.float32(expected)

    def test_nan(self) -> None:
        assert np.isnan(round_to_e2m1(np.array([np.nan]))[0])
        with pytest.raises(ValueError, match="NaN"):
            encode_e2m1(np.array([np.nan]))
        with pytest.raises(ValueError):
            decode_e2m1(np.array([16]))

    def test_grid_is_the_spec_table(self) -> None:
        # Table 5: bias 1, max normal 2^2 * 1.5, min normal 1.0, subnormal 0.5.
        assert E2M1_VALUES.tolist() == [0, 0.5, 1, 1.5, 2, 3, 4, 6]


class TestE8M0:
    def test_codes(self) -> None:
        assert encode_e8m0(np.array([0, -127, 127, np.nan])).tolist() == [
            127,
            0,
            254,
            255,
        ]
        dec = decode_e8m0(np.array([127, 0, 254, 255], dtype=np.uint8))
        assert dec[0] == 1.0 and dec[1] == 2.0**-127 and dec[2] == 2.0**127
        assert np.isnan(dec[3])

    def test_invalid(self) -> None:
        with pytest.raises(ValueError):
            encode_e8m0(np.array([128]))
        with pytest.raises(ValueError):
            encode_e8m0(np.array([0.5]))


def _block(values: list[float], size: int = 32) -> np.ndarray:
    out = np.zeros(size, dtype=np.float32)
    out[: len(values)] = values
    return out


class TestMXFP4:
    def test_scale_and_clamp(self) -> None:
        # amax 7.5: largest power of two <= 7.5 is 4 = 2^2; / 2^emax(E2M1 = 2) gives X = 1.
        # 7.5 / X exceeds max normal 6 and is clamped (Section 6.3 step 2).
        x = _block([7.5, 5.0, 0.25, -2.5, 1.75])[None, :]
        q = quantize_operand(x, "mxfp4", axis=1)
        assert q.block_scales is not None
        assert np.all(q.block_scales == 1.0)
        assert q.values[0, :5].tolist() == [6.0, 4.0, 0.0, -2.0, 2.0]
        assert q.global_scale == 1.0

    def test_small_block(self) -> None:
        # amax 0.1: floor(log2 0.1) = -4, X = 2^(-4-2) = 2^-6.
        x = _block([0.1, 0.05, -0.02])[None, :]
        q = quantize_operand(x, "mxfp4", axis=1)
        assert q.block_scales is not None and q.block_scales[0, 0] == 2.0**-6
        # 0.1/X = 6.4 -> 6; 0.05/X = 3.2 -> 3; 0.02/X = 1.28 -> 1.5
        assert q.values[0, :3].tolist() == [6 * 2**-6, 3 * 2**-6, -1.5 * 2**-6]

    def test_blocks_are_independent_and_partial_block_padded(self) -> None:
        x = np.concatenate([_block([100.0, 1.0]), _block([0.5], size=8)])[None, :]
        q = quantize_operand(x, "mxfp4", axis=1)
        assert q.values.shape == (1, 40)
        assert q.block_scales is not None
        assert q.block_scales[0, 0] == 2.0**4  # floor(log2 100) = 6, 6 - 2
        assert q.block_scales[0, 32] == 2.0**-3  # 0.5 -> -1 - 2
        assert q.values[0, 1] == 0.0  # 1/16 = 0.0625 is below the E2M1 half-subnormal
        assert q.values[0, 32] == 0.5

    def test_zero_and_nan_blocks(self) -> None:
        x = np.concatenate([np.zeros(32), _block([1.0, np.nan])])[None, :]
        q = quantize_operand(x.astype(np.float32), "mxfp4", axis=1)
        assert q.block_scales is not None
        assert q.block_scales[0, 0] == 2.0**-127
        assert np.all(q.values[0, :32] == 0)
        assert np.all(np.isnan(q.values[0, 32:]))  # X = NaN makes the block NaN (5.1)

    def test_axis(self) -> None:
        rng = np.random.default_rng(0)
        x = rng.standard_normal((64, 3)).astype(np.float32)
        q0 = quantize_operand(x, "mxfp4", axis=0)
        q1 = quantize_operand(x.T.copy(), "mxfp4", axis=1)
        np.testing.assert_array_equal(q0.values, q1.values.T)
        assert q0.block_shape == (32, 1)

    def test_values_are_element_times_power_of_two(self) -> None:
        rng = np.random.default_rng(1)
        x = (rng.standard_normal((4, 96)) * 3).astype(np.float32)
        q = quantize_operand(x, "mxfp4", axis=1)
        assert q.block_scales is not None
        elems = q.values / q.block_scales
        assert np.all(np.isin(np.abs(elems), E2M1_VALUES))
        _, e = np.frexp(q.block_scales)
        np.testing.assert_array_equal(np.ldexp(0.5, e), q.block_scales)


class TestMXFP8:
    def test_e4m3(self) -> None:
        # amax 1: X = 2^(0 - 8). 0.3 / X = 76.8 -> E4M3 step 8 in [64, 128) -> 80.
        x = _block([1.0, 0.3, -0.001])[None, :]
        q = quantize_operand(x, "mxfp8_e4m3", axis=1)
        assert q.block_scales is not None and q.block_scales[0, 0] == 2.0**-8
        assert q.values[0, 0] == 1.0
        assert q.values[0, 1] == np.float32(80 * 2**-8)
        # 0.001 / X = 0.256 -> E4M3 normal step 2^-5 in [0.25, 0.5) -> 0.25
        assert q.values[0, 2] == np.float32(-0.25 * 2**-8)

    def test_e4m3_max_maps_to_448(self) -> None:
        x = _block([448.0, 500.0])[None, :]  # floor(log2 500) = 8 -> X = 1; 500 clamps
        q = quantize_operand(x, "mxfp8_e4m3", axis=1)
        assert q.values[0, :2].tolist() == [448.0, 448.0]

    def test_e5m2(self) -> None:
        # emax 15: X = 2^-15. 0.3 / X = 9830.4 -> E5M2 step 2048 in [8192, 16384) -> 10240.
        x = _block([1.0, 0.3])[None, :]
        q = quantize_operand(x, "mxfp8_e5m2", axis=1)
        assert q.block_scales is not None and q.block_scales[0, 0] == 2.0**-15
        assert q.values[0, 1] == np.float32(10240 * 2**-15)


class TestNVFP4:
    def test_two_blocks(self) -> None:
        # global amax 2688 = 448 * 6 -> s_global = 1.
        # block 0: s_block = (2688 / 6) / 1 = 448; 1000 / 448 = 2.23 -> 2 -> 896.
        # block 1: amax 3 -> s_block = 0.5; 0.7 / 0.5 = 1.4 -> 1.5 -> 0.75; 0.6 -> 1.2 -> 1.0.
        x = np.zeros(32, dtype=np.float32)
        x[:2] = [2688.0, 1000.0]
        x[16:19] = [3.0, 0.7, -0.6]
        q = quantize_operand(x[None, :], "nvfp4", axis=1)
        assert q.global_scale == 1.0
        assert q.block_scales is not None
        assert q.block_scales[0, 0] == 448.0 and q.block_scales[0, 16] == 0.5
        assert q.values[0, :2].tolist() == [2688.0, 896.0]
        assert q.values[0, 16:19].tolist() == [3.0, 0.75, -0.5]

    def test_block_scale_rounded_to_e4m3(self) -> None:
        # Block 1 amax 1.3 with s_global = 1: s_block = 1.3 / 6 = 0.21667 -> E4M3 step 2^-6 in
        # [0.125, 0.25) -> 14 * 2^-6 = 0.21875. 1.3 / 0.21875 = 5.94 -> 6 -> 1.3125.
        x = np.zeros(32, dtype=np.float32)
        x[0] = 2688.0
        x[16] = 1.3
        q = quantize_operand(x[None, :], "nvfp4", axis=1)
        assert q.block_scales is not None and q.block_scales[0, 16] == 0.21875
        assert q.values[0, 16] == np.float32(1.3125)

    def test_global_scale_and_dequantisation(self) -> None:
        rng = np.random.default_rng(2)
        x = (rng.standard_normal((3, 64)) * 0.05).astype(np.float32)
        q = quantize_operand(x, "nvfp4", axis=1)
        amax = np.float32(np.max(np.abs(x)))
        assert q.global_scale == float(np.float32(amax / np.float32(2688.0)))
        assert q.block_scales is not None
        elems = q.values / q.block_scales
        assert np.all(np.isin(np.abs(elems[q.block_scales > 0]), E2M1_VALUES))
        rel = np.linalg.norm(q.dequantized() - x) / np.linalg.norm(x)
        assert 0 < rel < 0.2

    def test_zero_tensor(self) -> None:
        q = quantize_operand(np.zeros((2, 16), dtype=np.float32), "nvfp4", axis=1)
        assert q.global_scale == 1.0 and np.all(q.values == 0)

    def test_2d_blocks_share_scales(self) -> None:
        rng = np.random.default_rng(3)
        w = rng.standard_normal((32, 32)).astype(np.float32)
        w[0, 0] = 50.0  # outlier in tile (0, 0)
        q2 = quantize_operand(w, "nvfp4", axis=0, block_2d=True)
        q1 = quantize_operand(w, "nvfp4", axis=0)
        assert q2.block_scales is not None and q1.block_scales is not None
        for r in (0, 16):
            for c in (0, 16):
                tile = q2.block_scales[r : r + 16, c : c + 16]
                assert np.all(tile == tile[0, 0])
        # 1D blocks along K (axis 0): column 1's block does not see the outlier.
        assert q1.block_scales[0, 1] < q2.block_scales[0, 1]
        assert q2.block_shape == (16, 16)

    def test_invalid(self) -> None:
        with pytest.raises(ValueError, match="non-finite"):
            quantize_operand(np.array([[np.inf] * 16]), "nvfp4", axis=1)
        with pytest.raises(ValueError, match="2-D"):
            quantize_operand(np.ones((2, 2, 16)), "nvfp4", axis=2, block_2d=True)


class TestOtherFormats:
    def test_fp8_tensor_scale(self) -> None:
        x = np.array([[4.48, -1.0, 0.001]], dtype=np.float32)
        q = quantize_operand(x, "fp8_e4m3_tensor", axis=1)
        assert q.global_scale == float(np.float32(np.float32(4.48) / np.float32(448)))
        assert q.values[0, 0] == 448.0
        assert q.block_scales is None
        np.testing.assert_allclose(q.dequantized(), x, rtol=2**-4)

    def test_elementwise_matches_quantize_tensor(self) -> None:
        from systolic_drift.dtypes import quantize_tensor

        x = np.random.default_rng(4).standard_normal((3, 5)).astype(np.float32)
        for fmt in ("fp32", "bf16", "fp16", "fp8_e4m3", "fp8_e5m2"):
            q = quantize_operand(x, fmt, axis=1)
            np.testing.assert_array_equal(q.values, quantize_tensor(x, fmt))
            assert q.global_scale == 1.0

    def test_errors(self) -> None:
        with pytest.raises(ValueError, match="Unsupported operand format"):
            quantize_operand(np.ones((2, 2)), "int4", axis=1)
        with pytest.raises(ValueError, match="block_2d"):
            quantize_operand(np.ones((2, 32)), "mxfp4", axis=1, block_2d=True)
        with pytest.raises(ValueError, match="axis"):
            quantize_operand(np.ones((2, 32)), "mxfp4", axis=2)
        assert "nvfp4" in SUPPORTED_OPERAND_FORMATS

    @pytest.mark.parametrize("fmt", SUPPORTED_OPERAND_FORMATS)
    def test_values_exact_in_float32(self, fmt: str) -> None:
        x = (np.random.default_rng(5).standard_normal((4, 64)) * 2).astype(np.float32)
        q = quantize_operand(x, fmt, axis=1)
        assert q.values.dtype == np.float32
        assert np.all(np.isfinite(q.values))


class TestBlockSizeOverride:
    def test_non_standard_block_size(self) -> None:
        from systolic_drift.formats import is_standard_block_size, standard_block_size

        x = np.zeros((1, 32), dtype=np.float32)
        x[0, 0], x[0, 16] = 100.0, 1.0
        std = quantize_operand(x, "mxfp4", axis=1)
        small = quantize_operand(x, "mxfp4", axis=1, block_size=16)
        assert std.block_scales is not None and small.block_scales is not None
        assert std.values[0, 16] == 0.0  # shares the outlier's scale (2^4): 1/16 -> 0
        assert small.values[0, 16] == 1.0  # own block: exact
        assert small.block_scales[0, 16] == 2.0**-2
        assert standard_block_size("mxfp4") == 32 and standard_block_size("nvfp4") == 16
        assert standard_block_size("bf16") is None
        assert is_standard_block_size("nvfp4", 16) and not is_standard_block_size(
            "nvfp4", 32
        )
        assert is_standard_block_size("mxfp4", None)

    def test_nvfp4_block_size(self) -> None:
        x = np.random.default_rng(6).standard_normal((2, 64)).astype(np.float32)
        q = quantize_operand(x, "nvfp4", axis=1, block_size=32)
        assert q.block_scales is not None
        assert np.all(q.block_scales[:, :32] == q.block_scales[:, :1])

    @pytest.mark.parametrize(
        ("fmt", "bs"), [("bf16", 16), ("mxfp4", 0), ("mxfp4", True)]
    )
    def test_invalid(self, fmt: str, bs: int) -> None:
        with pytest.raises(ValueError):
            quantize_operand(np.ones((1, 32)), fmt, axis=1, block_size=bs)
