# SystolicDrift Reliability

SystolicDrift measures how arithmetic choices (operand format, accumulator precision, reduction order, batch shape, execution path) change the numerics of LLM inference. All arithmetic is software emulation on CPU or MPS. No result is a hardware measurement.

## Try it

Needs Python 3.10 or newer. The demo builds a small random-weight model in memory, so no model is downloaded:

```bash
pip install systolic-drift
systolic-drift demo --html
```

Its numbers show what each experiment produces. They are not findings, because the weights are random.

## Commands

| Command | Question |
| --- | --- |
| `audit` | How far do per-token log-probs move between execution paths? |
| `batch-audit` | Is a request bitwise invariant to batch, padding and chunked prefill? |
| `impact`, `study` | How do operand formats and accumulators change projections and logits? |
| `mitigate` | What is the cheapest evaluated mixed-precision plan within an error budget? |
| `simulate`, `ablation` | How do systolic dataflow and loop order change matmul drift? |
| `report`, `reproduce`, `diff` | Render, re-run and compare result directories |

Model experiments support Llama-family checkpoints.

## Documentation

- [Repository and measured results](https://github.com/BhargavKumarNath/SystolicDrift-Reliability)
- [Getting started](https://github.com/BhargavKumarNath/SystolicDrift-Reliability/blob/main/docs/getting-started.md)
- [Bring your own model](https://github.com/BhargavKumarNath/SystolicDrift-Reliability/blob/main/docs/bring-your-own-model.md)
- [CLI reference](https://github.com/BhargavKumarNath/SystolicDrift-Reliability/blob/main/docs/cli-reference.md)
- [Changelog](https://github.com/BhargavKumarNath/SystolicDrift-Reliability/blob/main/CHANGELOG.md)
