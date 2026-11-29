"""Matmul-level v0.4 study on a tiny spec: structure, controls and artifacts."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from systolic_drift.arithmetic_study import (
    StudySpec,
    make_workload,
    run_arithmetic_study,
    write_study_artifacts,
)
from systolic_drift.formats import quantize_operand

TINY = StudySpec(
    m=4,
    n=8,
    hopper_k=(64, 256),
    promotion_intervals=(32, None),
    block_k=128,
    block_sizes=(16, 32),
    outlier_factors=(1.0, 50.0),
    outlier_channels=(3, 70),
    chunk_sizes=(16, None),
)


@pytest.fixture(scope="module")
def rows() -> list[dict]:
    return run_arithmetic_study(TINY)


def test_row_ids_unique_and_deterministic(rows: list[dict]) -> None:
    ids = [r["row_id"] for r in rows]
    assert len(ids) == len(set(ids))
    again = run_arithmetic_study(TINY)
    assert [r["row_id"] for r in again] == ids
    for a, b in zip(rows, again, strict=True):
        assert a == b


def test_accumulator_rows_share_quantisation_error(rows: list[dict]) -> None:
    for k in TINY.hopper_k:
        group = [r for r in rows if r["study"].startswith("S1") and r["k"] == k]
        assert len({r["quant_rel_l2"] for r in group}) == 1
        ref = [r for r in group if r["accumulator"] == "fp64"]
        assert len(ref) == 1 and ref[0]["accum_rel_l2"] == 0.0
    for fmt in TINY.reduction_formats:
        for f in (1.0, 50.0):
            group = [
                r
                for r in rows
                if r["study"] == "S3_reduction"
                and r["format"] == fmt
                and r["outlier_factor"] == f
            ]
            assert len({r["quant_rel_l2"] for r in group}) == 1


def test_block_rows_are_pure_quantisation_and_labelled(rows: list[dict]) -> None:
    s2 = [r for r in rows if r["study"] == "S2_block_scaling"]
    assert all(r["accum_rel_l2"] == 0.0 for r in s2)
    std = {(r["format"], r["block_size"]): r["standard_format"] for r in s2}
    assert std[("mxfp4", 32)] and not std[("mxfp4", 16)]
    assert std[("nvfp4", 16)] and not std[("nvfp4", 32)]
    assert std[("bf16", None)]


def test_promotion_counts(rows: list[dict]) -> None:
    r = next(
        r
        for r in rows
        if r["study"] == "S1_hopper_nc"
        and r["k"] == 256
        and r["promotion_interval"] == 32
    )
    assert r["promotions"] == 4 * 8 * 8
    assert r["promotions_per_mac"] == pytest.approx(1 / 32)


def test_outliers_and_saturation() -> None:
    a, _ = make_workload(2, 64, 3, seed=0, outlier_factor=100.0, outlier_channels=(1,))
    base, _ = make_workload(2, 64, 3, seed=0)
    np.testing.assert_array_equal(a[:, 1], base[:, 1] * np.float32(100))
    np.testing.assert_array_equal(a[:, 2:], base[:, 2:])
    # A block whose max lies in [6, 8) * X saturates under the OCP MX scale rule.
    x = np.zeros((1, 32), dtype=np.float32)
    x[0, 0] = 7.0
    assert quantize_operand(x, "mxfp4", axis=1).saturated == 1
    assert quantize_operand(x * 0.8, "mxfp4", axis=1).saturated == 0


def test_invalid_spec() -> None:
    with pytest.raises(ValueError):
        run_arithmetic_study(StudySpec(block_k=16, outlier_channels=(20,)))
    with pytest.raises(ValueError):
        run_arithmetic_study(StudySpec(promotion_intervals=(48,)))


def test_artifacts(rows: list[dict], tmp_path: Path) -> None:
    out = write_study_artifacts(
        rows, TINY, {"numpy": np.__version__}, tmp_path, "t", "cmd"
    )
    for name in ("manifest.json", "study.csv", "summary.json", "report.md"):
        assert (out / name).is_file()
    assert (out / "figures" / "hopper_accumulation_vs_nc.png").is_file()
    with open(out / "study.csv", newline="") as f:
        assert len(list(csv.DictReader(f))) == len(rows)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["spec"]["block_k"] == 128
    report = (out / "report.md").read_text()
    assert "not validated on Hopper hardware" in report and "S1b" in report
