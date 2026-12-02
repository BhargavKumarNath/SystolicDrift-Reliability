# Continuous integration

Four workflows live in `.github/workflows/`. Each job is named after the capability it protects.

Each gating workflow ends in a single summary job, **CI gate** or **Regression gate**. Set those two as required checks in branch protection, rather than the individual jobs.

| Workflow | Trigger | Gates | Runner |
| --- | --- | --- | --- |
| `ci.yml` | Every push to `main`, every PR, manual | yes | Ubuntu, plus macOS 15 arm64 for one test leg |
| `numerical-regression.yml` | Push to `main` touching `src/`, `scripts/`, `results/`, `pyproject.toml`, `uv.lock`, `.github/actions/` or the workflow; nightly 03:17 UTC; manual | yes | macOS 15 arm64 |
| `benchmarks.yml` | Weekly (Monday 04:41 UTC), manual | no | macOS 15 arm64, Ubuntu |
| `retry-runner-shortage.yml` | A failed run of any of the three above | no | Ubuntu |

Every workflow sets `UV_LOCKED=1`, so any `uv` command fails if `uv.lock` is out of date with `pyproject.toml`.

## Shared setup

Every job runs `actions/checkout@v7`, then the composite action `.github/actions/setup`:

| Input | Default | Effect |
| --- | --- | --- |
| `python-version` | `""` (`.python-version`, 3.12) | Python for `astral-sh/setup-uv` (cache enabled) |
| `model-cache` | `"false"` | Restores and saves `~/.cache/huggingface` under key `hf-smollm2-135m-93efa2f0` |
| `sync` | `"true"` | Runs `uv sync` (lint and packaging skip it) |

## ci.yml

| Job | What it runs |
| --- | --- |
| Lint and format | `uv run --only-dev ruff check --output-format github .`, `ruff format --check .` |
| Unit tests (Python, OS) | `uv run pytest -ra` on Ubuntu with Python 3.10, 3.11, 3.12, 3.13, and on macOS 15 with 3.12 |
| Wheel and CLI | See the list below |
| Model integration (SmolLM2-135M) | `SYSTOLIC_DRIFT_RUN_SLOW=1 uv run pytest -m slow`: projection intervention, batch invariance, log-prob conformance on the real model |
| CI gate | Needs all four jobs. Writes a results table to the run summary and fails unless every job succeeded |

The "Wheel and CLI" job:
1. Builds the sdist and wheel with `uv build`.
2. Installs the wheel into a clean venv.
3. Imports every module from `site-packages`.
4. Loads both packaged prompt sets.
5. Runs `--version` and every subcommand's `--help` from the installed wheel.
6. Runs `simulate` on both engines and asserts that they agree.

## numerical-regression.yml

The `regression` job is one matrix with `fail-fast: false`. Each shard runs four steps:

1. **Set up**, with `model-cache` taken from the shard's `model` field.
2. **Run the experiment** at the pinned model revision, on CPU with an FP32 model, writing to `out/run`.
3. **Gate** with `scripts/ci/gates/<gate>.sh out/run [arg]` against the committed canonical result.
4. **Upload** `out/run` as artifact `regression-<id>` (14 days, also on failure).

| Capability | Shards | Gate | Timeout |
| --- | --- | --- | ---: |
| Systolic array ablation | 144 configurations | `systolic_ablation.sh` | 30 min |
| Projection precision impact | layer 0, 15, 29 | `projection_impact.sh LAYER` | 45 min |
| Batch invariance | CPU | `batch_invariance.sh` | 30 min |
| Arithmetic format impact | layer 0, 15, 29; matmul study | `arithmetic_impact.sh LAYER`, `arithmetic_study.sh` | 45, 15 min |
| Selective precision | bf16-accumulation, fp8-promotion, weight-format | `selective_precision.sh FAMILY` | 75 min |
| Log-prob conformance | CPU paths (7 candidates) | `logprob_conformance.sh` | 30 min |

That is 13 shards. **Regression gate** needs the matrix, lists every shard's conclusion through the Actions API (`permissions: actions: read`), and fails unless the matrix succeeded.

The last green run on `main` is [46743870117](https://github.com/BhargavKumarNath/SystolicDrift-Reliability/actions/runs/46743870117) (commit `f8e0410`, all 13 shards, on its second attempt after a runner shortage).

### Runner shortages

GitHub-hosted macOS arm64 capacity is limited. A queued shard can be cancelled with "The job was not acquired by Runner of type hosted even after multiple attempts" before it runs a step, and **Regression gate** then fails with `regression matrix: abandoned` even though nothing failed.

`retry-runner-shortage.yml` handles this. When a run of `CI`, `Numerical regression` or `Benchmarks` fails, it lists the jobs of that attempt:
- if every failed job is one that never started (plus the summary gates), it waits 5 minutes and re-runs the failed jobs;
- if any job started and failed, it does nothing, so real regressions are never retried;
- it stops after attempt 2.

The re-run is made with `GITHUB_TOKEN`, which does not trigger further workflow runs, so a second shortage on the re-run needs a manual `gh run rerun <id> --failed`.

### Gate scripts

Each gate in `scripts/ci/gates/` sources `_lib.sh` and holds:
- its reference path;
- its tolerances;
- the calibration evidence for each tolerance, as comments next to the check.

| Helper | Behaviour |
| --- | --- |
| `result_dir ROOT` | First `experiment_*` under `ROOT`, else `ROOT` (the ablation writes flat) |
| `compare ...` | Gating `compare_results.py` call. A failure sets status 1 and the script continues |
| `report ...` | Informational comparison. Never fails |
| `check "title" cmd...` | Gating shell check. Prints `### title` and PASS or FAIL |
| `validity DIR [jq]` | Every `.checks` entry in `summary.json` is true, plus an optional extra condition |
| `finish` | Exits with the accumulated status |

Every check runs even after an earlier failure, so one run reports everything that broke. Each check's result is also appended to `$GITHUB_STEP_SUMMARY`.

### Comparator

`scripts/ci/compare_results.py` matches rows on `--key` columns and checks each column with an explicit tolerance. It is tested in `tests/test_ci_compare.py`.

| Option | Meaning |
| --- | --- |
| `--metric COL=RTOL[:ATOL]` | Pass if `abs(c - r) <= atol + rtol * abs(r)`. `COL=0` is exact |
| `--ratio COL=FACTOR[:FLOOR]` | Symmetric: with `a = max(abs(r), FLOOR)` and `b = max(abs(c), FLOOR)`, pass if `max(a, b) <= FACTOR * min(a, b)`. Bounds the candidate from below too |
| `--where COL=V1\|V2` | Restrict to rows whose column takes one of the values (repeatable, AND) |
| `--require-all` | Every reference row must be present (shards may otherwise cover a subset) |
| `--title` | Heading in the log and the step summary |

`scripts/ci/check_plan_selection.py`, tested in `tests/test_ci_plan_selection.py`, recomputes the sensitivity ranking from a run's `sensitivity.csv`. It then checks that every ranked plan overrides exactly the units that ranking implies.

### How tolerances were set

Every tolerance comes from measured drift, with a margin:

1. **Same platform, second process, on the M1:** every gated metric was bitwise identical. Same-platform repeats are exact, so any deviation on the M1 is a real change.
2. **MPS run of the same experiment:** a different FP32 backend, used as a proxy for cross-platform drift.
3. **Two runs on the GitHub runner** (macos-15-arm64, image 20261123, macOS 15.8.2, 3 torch threads): bitwise identical to each other, and numerically different from the M1 (macOS 27, 4 threads).

Bounds keep a 3x to 10x margin over the largest observed deviation. The comparison style depends on the metric:

| Metric | Comparison |
| --- | --- |
| At FP32 rounding level | Absolute bounds |
| Chaotic whole-model metrics, where all 210 projections round activations | Symmetric ratio bounds |
| Simulated cycles, operation counts, analytical cost, unit digests, budget selections | Exact |
| Wall-clock columns | Never compared |

These jobs check that the software reproduces its own committed results. None of them validates hardware behaviour.

### Runner-specific reference

Bitwise batch invariance depends on the platform's BLAS and SDPA kernels. On the runner:
- validity and deviation magnitudes pass against the M1 reference;
- 32 of 132 `bitwise_equal` outcomes differ from the M1.

The bitwise structure is therefore gated exactly against `results/ci_reference/macos-15-arm64/batch_invariance/`, and the M1 comparison is reported without gating. Provenance is in that directory's `PROVENANCE.md`.

### When a regression gate fails

1. Open the failing shard's log. Each check prints PASS or FAIL under its own heading, and the run summary repeats them.
2. Download artifact `regression-<id>` and check its validity gates in `summary.json` first. If they fail, the run is not interpretable. Fix the cause and don't touch tolerances.
3. If validity passes and only exact structure checks fail on a new runner image, the platform's kernels changed. Record the difference, then re-run.
4. Replace a runner reference only after two runs on the new image agree bitwise (`systolic-drift diff --rtol 0 --atol 0`). Commit those files and update `PROVENANCE.md`.
5. Never loosen a bound to make a failure pass without a new calibration measurement recorded in the gate script.

To reproduce a shard locally, copy its `run` command from the matrix, then run the gate:

```bash
uv run python scripts/run_model_impact.py --revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2 \
    --layers 29 --output-root out/run
scripts/ci/gates/projection_impact.sh out/run 29
```

## benchmarks.yml

The "Core kernel benchmark (OS)" job runs `scripts/benchmark_core.py --repeats 5` on macOS 15 and Ubuntu, and uploads `out/benchmarks/core_<os>.json` (kept 30 days).

Timings are informational. The job fails only if the vectorised engine stops matching the cycle engine bitwise, which the benchmark checks before timing.

## Dependabot

`.github/dependabot.yml` checks two things weekly:
- **GitHub Actions**, in both `/` and `/.github/actions/*` (the shared setup action holds `setup-uv` and `cache`);
- **uv dependencies**, at most 5 open PRs.

Dependency PRs run `ci.yml` only. The numerical regression runs after merge, on `main`, so merge major bumps one at a time and wait for Regression gate between them.
