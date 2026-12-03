# Contributing

## Setup and tests

```bash
uv sync
uv run ruff check . && uv run ruff format --check .
uv run pytest                                    # offline, tiny local models
SYSTOLIC_DRIFT_RUN_SLOW=1 uv run pytest -m slow  # downloads SmolLM2-135M (about 270 MB)
```

Commit `uv.lock` after changing dependencies. CI fails on a stale lock.

## Rules a change must keep

- No CUDA. Devices are `cpu` and `mps`.
- Core and Analysis modules import without torch (`tests/test_architecture.py`).
- Numerical error, simulated cycles, analytical cost and wall-clock time stay in separate columns.
- Every experiment gates on determinism and a bitwise control before reporting a metric.
- Describe results as software emulation. Nothing here is validated against hardware.
- Do not replace a committed result unless the change in numbers is intended and explained.

## Add a capability

1. Implement it in `src/systolic_drift/`, add a subcommand in `cli/` and register it in `cli/__init__.py`. Add the module to the import check in `.github/workflows/ci.yml`.
2. Add offline tests on a tiny model.
3. Write `docs/methods/<capability>.md` and `docs/findings/<capability>.md`, with the canonical result committed under `results/`.
4. Add a gate in `scripts/ci/gates/` and run it from `numerical-regression.yml`. Set tolerances from measured drift, and record the measurements as comments in the gate.

## Continuous integration

| Workflow | Runs | What it checks |
| --- | --- | --- |
| `ci.yml` | Every push and pull request | Lint, installed wheel, tests on Python 3.10, 3.12 and 3.13 |
| `numerical-regression.yml` | Pushes to `main`, nightly | Re-runs the committed experiments and compares them with the canonical results |
| `benchmarks.yml` | Weekly, not a gate | Core timings ([manual run](https://github.com/BhargavKumarNath/SystolicDrift-Reliability/actions/runs/47211100794)) |
| `release.yml` | `v*` tags | Build, publish to PyPI, create the GitHub Release |
| `retry-runner-shortage.yml` | Failed runs | Re-runs jobs that never got a runner |

The nightly regression of 2026-11-29 ([run](https://github.com/BhargavKumarNath/SystolicDrift-Reliability/actions/runs/46259471598)) failed because tolerances had not been calibrated on the GitHub runner. Commit `da74aa7` fixed it. The evidence for each tolerance is in the gate scripts.

If a regression gate fails, check the validity gates in the downloaded `summary.json` first. Never loosen a bound without a new measurement.

## Releasing

PyPI publishing uses trusted publishing (OIDC), so no token is stored.

One-time setup:
1. On <https://pypi.org/manage/account/publishing/>, add a pending publisher: project `systolic-drift`, owner `BhargavKumarNath`, repository `SystolicDrift-Reliability`, workflow `release.yml`, environment `pypi`.
2. In the GitHub repository settings, create the environment `pypi` with yourself as required reviewer.

Each release:
1. Update the version in `pyproject.toml`, run `uv lock`, and update `CITATION.cff` and `CHANGELOG.md`.
2. Write `docs/releases/v<version>.md`.
3. After CI and the numerical regression pass on `main`, tag the commit and push the tag. A published version cannot be uploaded again.

## Figures

`scripts/make_showcase_figures.py` and `scripts/make_charts.py` regenerate `figures/` from committed results. `scripts/make_social_preview.py` regenerates `docs/social-preview.png`.
