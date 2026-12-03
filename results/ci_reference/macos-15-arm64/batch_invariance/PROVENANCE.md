# v0.3 batch-invariance CI reference (GitHub-hosted macos-15-arm64)

This directory holds a **CI reference only**. The canonical v0.3 result is still
`results/batch_invariance/experiment_20261203T214049Z_a8d2a918` (bitwise identical to the earlier `20261128T234128Z_0e3dd5d7`), measured on the M1 running macOS 27.

Bitwise batch invariance depends on the BLAS and SDPA kernels of the platform. On the
GitHub runner the bitwise structure differs from the M1 reference:
- 32 of 132 `bitwise_equal` outcomes differ;
- 56 `positions_differing` values differ.

The deviation magnitudes still pass the absolute bounds calibrated against M1. The
`numerical-regression.yml` "Batch invariance" shard (`scripts/ci/gates/batch_invariance.sh`) therefore gates the bitwise structure exactly against this
directory and reports the comparison with the M1 reference without gating on it.

Provenance:
- Produced by `python scripts/run_batch_invariance.py --revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2 --output-root out/v03`,
  workflow `Numerical regression`, job `v0.3 batch invariance (CPU)` (now the "Batch invariance (CPU)" shard).
- Runs 46251028835 (push, 2026-11-29T10:10Z) and 46259471598 (schedule, 2026-11-29T11:53Z). Image
  `macos-15-arm64` 20261123.0558.1, macOS 15.8.2, torch 2.15.0 (Accelerate BLAS), 3 torch threads.
- The two runs are bitwise identical in attribution.csv, comparisons.csv, contexts.csv and
  kernel_probe.csv (`systolic-drift diff --rtol 0 --atol 0`). The files here are from run 46259471598.
- Only the gated CSVs, `summary.json` and `manifest.json` are kept (no figures, no logit JSON).

If this gate fails on a later runner image while validity and magnitudes pass, the platform kernels changed.
Record it, download the job artifact, and replace these files only after two runs on the new image agree bitwise.
