# Contributing

Setup, constraints and the full workflow are in [docs/development.md](docs/development.md).

## Run the tests

```bash
uv sync
uv run ruff check . && uv run ruff format --check .
uv run pytest                                    # offline, tiny local models
SYSTOLIC_DRIFT_RUN_SLOW=1 uv run pytest -m slow  # downloads SmolLM2-135M (about 270 MB)
```

## Add a capability

Follow [Adding a capability](docs/development.md#adding-a-capability): implementation and CLI subcommand, offline tests, method doc, canonical result, findings doc, calibrated CI gate.

## Rules a change must keep

- No CUDA. Devices are `cpu` and `mps`.
- Core and Analysis modules import without torch.
- Numerical error, simulated cycles, analytical cost and wall-clock time stay in separate columns.
- Every experiment gates on determinism and a bitwise control before reporting a metric.
- Describe results as software emulation. Nothing here is validated against hardware.
- Do not replace a committed result unless the change in numbers is intended and explained.

## Pull requests

Branch from `main`, keep the change focused, and fill in the pull request template. **CI gate** must pass. The numerical regression runs after merge.
