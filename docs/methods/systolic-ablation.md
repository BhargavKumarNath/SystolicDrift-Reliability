# Method: systolic array ablation

How much do array geometry, dataflow, tile loop order and accumulator precision change rounding drift in one matmul? Every schedule sees bit-identical quantised operands. Only the order and precision of the partial-sum additions change.

Results: [findings/systolic-ablation.md](../findings/systolic-ablation.md).

## Why order matters

Floating-point addition is not associative. On a systolic array, the dataflow and loop order fix the parenthesisation of the K-axis reduction. A narrow accumulator (BF16, FP16) turns different addition trees into measurably different results.

## Schedules

| Dataflow and loop order | What stays in the PEs | K reduction | Preload and drain |
| --- | --- | --- | --- |
| `weight_stationary`, `M-N-K` or `K-M-N` | Weight tile `(K_t <= R, N_t <= C)` | Chunked: one partial sum per K tile (`ws_chunked_kR`) | `R` preload cycles on every `(k, n)` change |
| `weight_stationary`, `K-N-M` | Same, kept across all M tiles | Chunked (`ws_chunked_kR`) | `R` preload cycles once per `(k, n)` block |
| `output_stationary`, `M-N-K` | Output tile `(M_t <= R, N_t <= C)` across all K tiles | Sequential over the full K (`os_seq_k`) | `R` drain cycles once per `(m, n)` tile |
| `output_stationary`, `K-M-N` or `K-N-M` | Output tile, reset per K tile | Chunked (`os_chunked_kR`) | `R` drain cycles per `(m, n, k)` tile |

Weight-stationary streams activations east and partial sums south from 0. Output-stationary streams activations east and weights south.

## Procedure

1. Extract layer-15 `self_attn.q_proj` and `mlp.down_proj` inputs and weights from SmolLM2-135M with forward hooks. Use `seq_len = 16`, sliced to `(M, K, N) = (16, 256, 256)` (1,048,576 MACs). `--source synthetic` uses seeded Gaussian workloads instead (offline).
2. Quantise A and B once per input dtype, so every schedule consumes identical operands.
3. Run the grid: arrays `8x8` and `16x16`, both dataflows, three loop orders, input dtypes `bf16` and `fp8_e4m3`, accumulators `fp32`, `fp16` and `bf16`. That is 72 configurations per projection, 144 runs.
4. Round every PE multiply and add in the accumulator dtype (IEEE RNE).

## Metrics

Two references separate the error sources:

| Reference | Isolates |
| --- | --- |
| FP64 product of the quantised operands | Accumulation and reduction order only |
| FP64 product of the unquantised operands | End-to-end error, including operand quantisation |

Per run, the metrics are:
- **error:** cosine similarity, relative L2, max absolute error, error over the top 1% of output magnitudes (`top1p_*`), non-finite count;
- **cost:** simulated total, compute, fill and drain cycles, utilisation, weight loads, output drains;
- **time:** measured `wall_time_sec`.

## Run

```bash
uv run systolic-drift ablation --source huggingface --output-dir out/ablation
uv run python scripts/run_experiments.py              # same, writes results/
uv run python scripts/make_charts.py                  # figures/ from results/ablation_summary.csv
uv run systolic-drift simulate --dataflow output_stationary --loop-order M-N-K --acc-dtype bf16   # one point
```

The canonical grid takes 3.7 s on an M1.

## Limits

- Two middle-layer projections with K and N sliced to 256. Full-size K (576 to 1536) is covered by [projection-impact](projection-impact.md).
- Each matmul is evaluated alone. Propagation through the model is the projection-impact experiment.
- The cycle model is idealised: PE wavefront, preload and drain only. It has no DRAM bandwidth, no contention and no double-buffered preload. Cycles do not depend on accumulator precision.
