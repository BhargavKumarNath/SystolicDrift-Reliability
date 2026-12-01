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

CI runs `ruff format --check`, so unformatted code fails the "Lint and format" job.

## Tests

`uv run pytest` runs the offline suite: 542 tests pass and 3 are skipped. Tests use tiny Llama models built in memory, so they need no download.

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

1. Implement the experiment in `src/systolic_drift/` (runtime plus a `*_reporting` module) and a subcommand in `src/systolic_drift/cli/`. Register it in `cli/__init__.py`, and add the module to the import list of the "Wheel and CLI" job in `ci.yml`.
2. Add offline tests on a tiny model, plus one `slow` test on SmolLM2-135M if the real model matters.
3. Write `docs/methods/<capability>.md`. Add the command to [cli-reference.md](cli-reference.md).
4. Produce the canonical result on the reference machine, at the pinned revision, under `results/<capability>/`. Write `docs/findings/<capability>.md` from it.
5. Calibrate CI tolerances:
   1. Re-run in a second process, which should be bitwise identical.
   2. Re-run on MPS, or on another backend, to measure cross-platform drift.
   3. Set bounds with a margin over the observed drift.
6. Add `scripts/ci/gates/<capability>.sh` (source `_lib.sh`, put the calibration notes in comments) and one matrix entry in `numerical-regression.yml`:

   ```yaml
   - id: my-capability            # artifact name: regression-my-capability
     capability: My capability    # job name on the Actions page
     shard: CPU                   # optional, shown in parentheses
     gate: my_capability          # scripts/ci/gates/my_capability.sh
     arg: ""                      # optional extra gate argument
     timeout: 30
     model: true                  # restore the model cache
     run: uv run systolic-drift <command> --revision "$MODEL_REVISION" --no-figures --output-root out/run
   ```

   Add a matrix entry and a gate script, not a new job. Keep version numbers out of job names, artifact names and summary titles.

7. Replay the gate locally against the run output, then once against a planted regression, to confirm it fails.

## Regenerating results and figures

```bash
uv run python scripts/run_experiments.py --source huggingface   # systolic ablation -> results/
uv run python scripts/make_charts.py                            # ablation charts -> figures/
uv run python scripts/make_showcase_figures.py                  # README figures -> figures/, from committed results
uv run python scripts/analyze_position_sensitivity.py results/model_impact/experiment_20261128T150446Z_cd7dfd45
uv run python scripts/benchmark_core.py --repeats 5             # Core timings, checks engine parity first
```

Replacing a canonical result changes what CI gates against. Re-run the experiment twice and diff the two runs at zero tolerance. Then update:
- the reference path in the gate script;
- the findings doc;
- any README numbers taken from it.

To check that a code change leaves results unchanged:

```bash
uv run systolic-drift reproduce results/model_impact/experiment_20261128T150446Z_cd7dfd45 --diff -- --no-figures
```
