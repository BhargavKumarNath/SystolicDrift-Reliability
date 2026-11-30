"""Provenance: ``git_state`` records the commit, dirtiness and the dirty paths."""

from __future__ import annotations

import subprocess
from types import SimpleNamespace

import pytest

from systolic_drift import experiment


def _fake_run(outputs: dict[str, tuple[int, str]]):
    def run(cmd, **kwargs):
        code, out = outputs[cmd[1]]
        return SimpleNamespace(returncode=code, stdout=out)

    return run


def test_clean_tree(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        subprocess, "run", _fake_run({"rev-parse": (0, "abc\n"), "status": (0, "")})
    )
    assert experiment.git_state() == {
        "commit": "abc",
        "dirty": False,
        "dirty_paths": [],
    }


def test_dirty_paths_listed_and_results_excluded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    porcelain = " M src/a.py\n?? scripts/new.py\nR  old.py -> new.py\n?? results/x/manifest.json\n"
    monkeypatch.setattr(
        subprocess,
        "run",
        _fake_run({"rev-parse": (0, "abc\n"), "status": (0, porcelain)}),
    )
    state = experiment.git_state()
    assert state["dirty"] is True
    assert state["dirty_paths"] == ["new.py", "scripts/new.py", "src/a.py"]


def test_not_a_repository(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        subprocess, "run", _fake_run({"rev-parse": (128, ""), "status": (128, "")})
    )
    assert experiment.git_state() == {
        "commit": None,
        "dirty": None,
        "dirty_paths": None,
    }
