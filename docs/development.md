# Development

## Setup

```bash
uv sync                    # Python 3.12 from .python-version, locked deps including pytest and ruff
```

Use `uv add <pkg>` for dependencies and commit `uv.lock`. CI runs with `UV_LOCKED=1`, so a stale lock fails every job. `uv lock --check` catches that locally.

## Before every commit

```bash
uv run ruff check . && uv run ruff format . && uv run pytest
```

CI runs `ruff format --check`, so unformatted code fails the "Lint and package" job.

## Tests

`uv run pytest` runs the offline suite: 567 tests pass and 3 are skipped. Tests use tiny Llama models built in memory, so they need no download.

The three skipped tests are marked `slow`, and load SmolLM2-135M:

```bash
SYSTOLIC_DRIFT_RUN_SLOW=1 uv run pytest -m slow
```

| Area | Files |
| --- | --- |
| Rounding, simulator, engines | `test_simulator.py`, `test_simulator_engines.py` (bitwise parity of the two engines) |
| Tensor and logit metrics | `test_metrics.py`, `test_model_metrics.py` |
| Hooks and projection impact | `test_intervention.py`, `test_model_impact.py` |
| Batching, tracing, invariance | `test_batching.py`, `test_invariance.py`, `test_batch_invariance.py` |
| Formats and accumulators | `test_formats.py` (hand-derived OCP MX and NVFP4 vectors), `test_accumulators.py`, `test_arithmetic_impact.py`, `test_arithmetic_study.py` |
| Cost, Pareto, plans, mitigation | `test_cost.py`, `test_pareto.py`, `test_plans.py`, `test_mitigation.py` |
| Conformance | `test_conformance.py` |
| CLI | `test_cli.py` (every command on a tiny local checkpoint, including `reproduce` and `diff`) |
| Layering | `test_architecture.py` (Core and Analysis import without torch) |
| CI tooling | `test_ci_compare.py`, `test_ci_plan_selection.py` |

The slow tests live in `test_model_impact.py`, `test_batch_invariance.py` and `test_conformance.py`.

## Constraints

- **No CUDA.** Devices are `cpu` and `mps`. Linux installs CPU-only torch wheels (`[tool.uv.sources]` in `pyproject.toml`).
- **Keep the Core NumPy-only.** `test_architecture.py` fails if a Core or Analysis module imports torch, transformers or matplotlib.
- **Keep quantities apart.** Numerical error, `sim_` cycles, `cost_` analytical counts and `wall_` time use separate columns. A new metric picks one prefix.
- **Gate before measuring.** A new experiment needs a determinism check and a control that must match bitwise before any metric is reported.
- **Memory.** The reference machine has 8 GB. A new experiment declares a resource limit (like `--max-interventions`) that fails before the model runs.

## Adding a capability

1. Implement the experiment in `src/systolic_drift/` (runtime plus a `*_reporting` module) and a subcommand in `src/systolic_drift/cli/`. Register it in `cli/__init__.py`, and add the module to the import list of the "Lint and package" job in `ci.yml`.
2. Add offline tests on a tiny model, plus one `slow` test on SmolLM2-135M if the real model matters.
3. Write `docs/methods/<capability>.md`. Add the command to [cli-reference.md](cli-reference.md).
4. Produce the canonical result on the reference machine, at the pinned revision, under `results/<capability>/`. Write `docs/findings/<capability>.md` from it.
5. Calibrate CI tolerances:
   1. Re-run in a second process, which should be bitwise identical.
   2. Re-run on MPS, or on another backend, to measure cross-platform drift.
   3. Set bounds with a margin over the observed drift.
6. Add `scripts/ci/gates/<capability>.sh` (source `_lib.sh`, put the calibration notes in comments). Add the experiment and its gate to the matching job in `numerical-regression.yml`:

   ```yaml
   run: |
     ...
     uv run systolic-drift <command> --revision "$MODEL_REVISION" --no-figures --output-root out/my_capability
   gates: |
     ...
     my_capability.sh out/my_capability
   ```

   Add a new matrix entry only for a new area, or when an existing job would exceed its timeout. Keep version numbers out of job names, artifact names and summary titles.

7. Replay the gate locally against the run output, then once against a planted regression, to confirm it fails.

## Regenerating results and figures

```bash
uv run python scripts/run_experiments.py --source huggingface   # systolic ablation -> results/
uv run python scripts/make_charts.py                            # ablation charts -> figures/
uv run python scripts/make_showcase_figures.py                  # README figures -> figures/, from committed results
uv run python scripts/analyze_position_sensitivity.py results/model_impact/experiment_20261203T213953Z_45b63a62
uv run python scripts/benchmark_core.py --repeats 5             # Core timings, checks engine parity first
```

Replacing a canonical result changes what CI gates against. Re-run the experiment twice and diff the two runs at zero tolerance. Then update:
- the reference path in the gate script;
- the findings doc;
- any README numbers taken from it.

To check that a code change leaves results unchanged:

```bash
uv run systolic-drift reproduce results/model_impact/experiment_20261203T213953Z_45b63a62 --diff -- --no-figures
```

## Releasing

Pushing a `v*` tag runs `.github/workflows/release.yml`. It checks that the tag equals the version in `pyproject.toml` and that `docs/releases/<tag>.md` exists, builds the sdist and wheel, runs `twine check` and the demo from the wheel, publishes to PyPI, then creates the GitHub Release with the sdist, wheel and sample HTML report. A version published to PyPI cannot be uploaded again, so a fix needs a new version.

The package readme is [`pypi.md`](pypi.md), because PyPI does not resolve the repository-relative links in the main README.

### One-time setup (manual)

Publishing uses PyPI trusted publishing (OIDC), so no token is stored.

1. Create a PyPI account and enable two-factor authentication.
2. On <https://pypi.org/manage/account/publishing/>, add a pending GitHub publisher:

   | Field | Value |
   | --- | --- |
   | PyPI project name | `systolic-drift` |
   | Owner | `BhargavKumarNath` |
   | Repository name | `SystolicDrift-Reliability` |
   | Workflow name | `release.yml` |
   | Environment name | `pypi` |

3. In the GitHub repository, under **Settings**, **Environments**, create `pypi`. Add yourself as a required reviewer so that each publish waits for approval, and limit deployment to `v*` tags.

A pending publisher does not reserve the name until the first upload.

### Each release

1. Update the version in `pyproject.toml`, run `uv lock`, and update `CITATION.cff` and `CHANGELOG.md`.
2. Write `docs/releases/v<version>.md`.
3. Merge, wait for **CI gate** and **Regression gate**, then tag the merge commit and push the tag.

## Social preview

`uv run python scripts/make_social_preview.py` writes `docs/social-preview.png` (1280x640) from committed figures. GitHub has no API for it: upload it under **Settings**, **General**, **Social preview**.
