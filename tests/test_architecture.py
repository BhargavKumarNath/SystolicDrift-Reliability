"""Layering of SystolicDrift Core, Runtime and Analysis (v1.0).

Core (arithmetic, formats, accumulators, simulator, analytical cost) and Analysis (tensor,
logit, conformance, invariance and Pareto metrics) must stay usable without PyTorch,
Transformers or Matplotlib, so the numerical Core can be used and tested without a model.
Runtime modules (model loading, hooks, experiments) are the only ones that import torch.
Each check runs in a fresh interpreter so that modules imported by other tests do not leak in.
"""

import subprocess
import sys

import pytest

CORE = (
    "systolic_drift",
    "systolic_drift.dtypes",
    "systolic_drift.tiling",
    "systolic_drift.simulator",
    "systolic_drift.formats",
    "systolic_drift.accumulators",
    "systolic_drift.emulator",
    "systolic_drift.cost",
    "systolic_drift.arithmetic_study",
    "systolic_drift.tensors",
)
ANALYSIS = (
    "systolic_drift.metrics",
    "systolic_drift.model_metrics",
    "systolic_drift.invariance",
    "systolic_drift.pareto",
)
# The HTML report renders committed results, so it must work without the model stack too.
LIGHT_CLI = (
    "systolic_drift.cli",
    "systolic_drift.cli.simulate",
    "systolic_drift.cli.report",
    "systolic_drift.cli.demo",
    "systolic_drift.html_report",
)
HEAVY = ("torch", "transformers", "matplotlib")


@pytest.mark.parametrize("module", CORE + ANALYSIS + LIGHT_CLI)
def test_module_imports_without_heavy_dependencies(module):
    code = (
        "import importlib, sys\n"
        f"importlib.import_module({module!r})\n"
        f"print(','.join(m for m in {HEAVY!r} if m in sys.modules))\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    assert res.stdout.strip() == "", f"{module} imports {res.stdout.strip()}"
