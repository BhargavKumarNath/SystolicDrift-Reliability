"""Tests for scripts/ci/check_plan_selection.py (v0.5 selection consistency gate)."""

import csv
import importlib.util
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "results" / "mitigation" / "experiment_20261129T081501Z_cbab3aae"

_SPEC = importlib.util.spec_from_file_location(
    "check_plan_selection", ROOT / "scripts" / "ci" / "check_plan_selection.py"
)
assert _SPEC is not None and _SPEC.loader is not None
check_plan_selection = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(check_plan_selection)

pytestmark = pytest.mark.skipif(
    not (REFERENCE / "plans.csv").exists(), reason="canonical v0.5 result not present"
)


def _copy(tmp_path: Path) -> Path:
    out = tmp_path / "run"
    out.mkdir()
    for name in ("plans.csv", "sensitivity.csv"):
        shutil.copy(REFERENCE / name, out / name)
    return out


def _rewrite(path: Path, edit) -> None:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    fields = list(rows[0])
    edit(rows)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def test_canonical_result_is_self_consistent(tmp_path):
    run = _copy(tmp_path)
    checked, failures = check_plan_selection.check(run)
    assert failures == []
    # every ranked plan row of every family and prompt set
    assert checked > 0
    with open(run / "plans.csv", newline="") as f:
        ranked = [
            r
            for r in csv.DictReader(f)
            if r["kind"] in {"selective", "reverse_control"}
        ]
    assert checked == len(ranked)


def test_detects_wrong_digest(tmp_path):
    run = _copy(tmp_path)

    def corrupt(rows):
        r = next(r for r in rows if r["kind"] == "selective")
        r["overridden_units_digest"] = "0" * 16

    _rewrite(run / "plans.csv", corrupt)
    _, failures = check_plan_selection.check(run)
    assert len(failures) == 1


def test_detects_ranking_that_disagrees_with_kl(tmp_path):
    run = _copy(tmp_path)

    def swap_top(rows):
        fam = next(r for r in rows)["family"]
        base = next(r for r in rows)["base_config"]
        grp = sorted(
            (r for r in rows if r["family"] == fam and r["base_config"] == base),
            key=lambda r: int(r["rank"]),
        )
        grp[0]["kl_mean"], grp[-1]["kl_mean"] = grp[-1]["kl_mean"], grp[0]["kl_mean"]

    _rewrite(run / "sensitivity.csv", swap_top)
    _, failures = check_plan_selection.check(run)
    assert failures  # recorded rank no longer matches, and plan digests no longer match


def test_main_exit_codes(tmp_path):
    run = _copy(tmp_path)
    assert check_plan_selection.main([str(run)]) == 0
    _rewrite(
        run / "plans.csv",
        lambda rows: next(r for r in rows if r["kind"] == "reverse_control").update(
            overridden_units_digest="f" * 16
        ),
    )
    assert check_plan_selection.main([str(run)]) == 1
