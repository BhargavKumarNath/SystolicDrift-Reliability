"""Tests for the CI numerical-regression comparator (scripts/ci/compare_results.py)."""

import argparse
import csv
import importlib.util
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "compare_results",
    Path(__file__).resolve().parents[1] / "scripts" / "ci" / "compare_results.py",
)
assert _SPEC is not None and _SPEC.loader is not None
compare_results = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(compare_results)


def _csv(path: Path, rows: list[dict[str, object]]) -> Path:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


REF = [
    {"id": "a", "cfg": "x", "err": 1.0, "cycles": 100, "tag": "ws"},
    {"id": "b", "cfg": "y", "err": 2.0, "cycles": 200, "tag": "os"},
]


def _run(tmp_path: Path, cand: list[dict[str, object]], *extra: str) -> int:
    ref = _csv(tmp_path / "ref.csv", REF)
    cnd = _csv(tmp_path / "cand.csv", cand)
    return compare_results.main(
        ["--reference", str(ref), "--candidate", str(cnd), "--key", "id", *extra]
    )


def test_identical_passes(tmp_path: Path) -> None:
    assert (
        _run(tmp_path, REF, "--metric", "err=0", "--metric", "tag=0", "--require-all")
        == 0
    )


def test_within_and_beyond_tolerance(tmp_path: Path) -> None:
    cand = [dict(REF[0], err=1.0009), REF[1]]
    assert _run(tmp_path, cand, "--metric", "err=1e-3") == 0
    assert _run(tmp_path, cand, "--metric", "err=1e-4") == 1
    assert _run(tmp_path, cand, "--metric", "err=0:1e-3") == 0


def test_exact_integer_and_string_columns(tmp_path: Path) -> None:
    assert (
        _run(tmp_path, [dict(REF[0], cycles=101), REF[1]], "--metric", "cycles=0") == 1
    )
    assert _run(tmp_path, [dict(REF[0], tag="os"), REF[1]], "--metric", "tag=0") == 1


def test_subset_and_require_all(tmp_path: Path) -> None:
    assert _run(tmp_path, [REF[0]], "--metric", "err=0") == 0
    assert _run(tmp_path, [REF[0]], "--metric", "err=0", "--require-all") == 1
    assert _run(tmp_path, [dict(REF[0], id="zzz")], "--metric", "err=0") == 1


def test_where_filter(tmp_path: Path) -> None:
    cand = [REF[0], dict(REF[1], err=99.0)]
    assert _run(tmp_path, cand, "--metric", "err=0", "--where", "cfg=x") == 0
    assert _run(tmp_path, cand, "--metric", "err=0", "--where", "cfg=x|y") == 1


def test_nan_handling(tmp_path: Path) -> None:
    ref = _csv(tmp_path / "r.csv", [{"id": "a", "err": "nan"}])
    same = _csv(tmp_path / "c1.csv", [{"id": "a", "err": "nan"}])
    diff = _csv(tmp_path / "c2.csv", [{"id": "a", "err": "1.0"}])
    base = ["--reference", str(ref), "--key", "id", "--metric", "err=1"]
    assert compare_results.main([*base, "--candidate", str(same)]) == 0
    assert compare_results.main([*base, "--candidate", str(diff)]) == 1


def test_bad_metric_spec() -> None:
    with pytest.raises(SystemExit):
        compare_results.main(
            ["--reference", "r", "--candidate", "c", "--key", "id", "--metric", "err"]
        )


def test_ratio_metric_is_symmetric(tmp_path: Path) -> None:
    up = [dict(REF[0], err=2.9), REF[1]]
    down = [dict(REF[0], err=1.0 / 2.9), REF[1]]
    for cand in (up, down):
        assert _run(tmp_path, cand, "--ratio", "err=3") == 0
        assert _run(tmp_path, cand, "--ratio", "err=2.5") == 1
    # A relative tolerance this loose has no lower bound; the ratio check does.
    assert _run(tmp_path, [dict(REF[0], err=0.0), REF[1]], "--metric", "err=4") == 0
    assert _run(tmp_path, [dict(REF[0], err=0.0), REF[1]], "--ratio", "err=4") == 1


def test_ratio_floor_zero_and_strings(tmp_path: Path) -> None:
    ref = [{"id": "a", "v": 0.0}, {"id": "b", "v": ""}, {"id": "c", "v": 1e-14}]
    rpath = _csv(tmp_path / "r.csv", ref)

    def run(cand: list[dict[str, object]], spec: str) -> int:
        c = _csv(tmp_path / "c.csv", cand)
        return compare_results.main(
            ["--reference", str(rpath), "--candidate", str(c), "--key", "id"]
            + ["--ratio", spec]
        )

    same = [{"id": "a", "v": 0.0}, {"id": "b", "v": ""}, {"id": "c", "v": 1e-14}]
    assert run(same, "v=1.1") == 0
    # Below the floor both values clamp to it, so tiny differences pass.
    near = [{"id": "a", "v": 1e-13}, {"id": "b", "v": ""}, {"id": "c", "v": 5e-14}]
    assert run(near, "v=1.1:1e-12") == 0
    assert run(near, "v=1.1") == 1
    assert run([{"id": "a", "v": 0.0}, {"id": "b", "v": 0.5}], "v=2") == 1


def test_bad_ratio_spec() -> None:
    for bad in ("err=0.5", "err=x", "err"):
        with pytest.raises(argparse.ArgumentTypeError):
            compare_results.parse_ratio(bad)
