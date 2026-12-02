# SystolicDrift demo: 20261202T150214Z_f0f02a35

> The model has random weights, so these numbers demonstrate the method and are not findings about real LLMs. SystolicDrift measures how arithmetic choices (operand format, accumulator precision, reduction order, batch shape, execution path) change the numerics of LLM inference. All arithmetic is software emulation on CPU or MPS. No result is a hardware measurement.

## What ran

- Model: random-weight Llama built in memory (seed 0): 4 decoder layers, hidden size 128, MLP 256, 4 heads (2 KV), byte-level tokenizer (258 tokens). Nothing was downloaded.
- Prompts: the packaged `batch_v0_3.jsonl` and `smoke_v0_2.jsonl`, truncated to 32 byte tokens.
- Each section is a normal result directory written by the same code as the full command, with its own `report.md`.

## [1/4] Execution-path audit: per-token log-prob vs the CPU FP32 full forward (8 prompts + 8 greedy tokens each, 312 scored tokens)

| candidate | path | max \|delta\| | ratio range | mean KL | flips |
| --- | --- | --- | --- | --- | --- |
| decode | prefill=1 | 6.44e-06 | 1.0000 to 1.0000 | 9.88e-13 | 0/312 |
| bf16 | dtype=bfloat16 | 8.98e-02 | 0.9141 to 1.0827 | 2.21e-04 | 8/312 |
| bf16_decode | dtype=bfloat16,prefill=1 | 9.12e-02 | 0.9226 to 1.0955 | 2.23e-04 | 9/312 |

Full result: [`audit/experiment_20261202T150217Z_44a8adbc/report.md`](audit/experiment_20261202T150217Z_44a8adbc/report.md). Equivalent command on a real model: `systolic-drift audit`. Time: 1.8 s.

![delta_vs_logp.png](audit/experiment_20261202T150217Z_44a8adbc/figures/delta_vs_logp.png)

![ratio_deviation.png](audit/experiment_20261202T150217Z_44a8adbc/figures/ratio_deviation.png)

## [2/4] Batch invariance: each request alone vs the same request in other contexts (FP32, CPU)

| dimension | bitwise equal | positions differing | max \|logit err\| | flips |
| --- | --- | --- | --- | --- |
| batch_size | 14/14 | 0/448 | 0.00e+00 | 0 |
| composition | 24/24 | 0/768 | 0.00e+00 | 0 |
| order | 4/4 | 0/128 | 0.00e+00 | 0 |
| padding | 32/40 | 232/1280 | 5.48e-06 | 0 |
| prefill_chunk | 16/32 | 504/1024 | 1.05e-05 | 0 |

Full result: [`batch_audit/experiment_20261202T150219Z_9ad09d6e/report.md`](batch_audit/experiment_20261202T150219Z_9ad09d6e/report.md). Equivalent command on a real model: `systolic-drift batch-audit`. Time: 1.7 s.

![logit_deviation_by_context.png](batch_audit/experiment_20261202T150219Z_9ad09d6e/figures/logit_deviation_by_context.png)

## [3/4] Format ladder: layer 2 down_proj replaced by an emulated matmul (FP64 accumulation, so only the operand format changes)

| format | projection rel L2 | logit rel L2 | mean KL | flips |
| --- | --- | --- | --- | --- |
| BF16 | 2.37e-03 | 1.22e-03 | 9.61e-07 | 0 |
| FP8 E4M3 (per-tensor scale) | 3.68e-02 | 1.89e-02 | 2.34e-04 | 4 |
| MXFP8 E4M3 | 4.79e-02 | 2.38e-02 | 3.67e-04 | 3 |
| MXFP4 | 1.89e-01 | 9.46e-02 | 5.79e-03 | 14 |
| NVFP4 | 1.34e-01 | 6.84e-02 | 2.99e-03 | 17 |

Full result: [`formats/experiment_20261202T150220Z_071e36d2/report.md`](formats/experiment_20261202T150220Z_071e36d2/report.md). Equivalent command on a real model: `systolic-drift impact --config-set v0.4-formats`. Time: 0.1 s.

![projection_vs_logit_error.png](formats/experiment_20261202T150220Z_071e36d2/figures/projection_vs_logit_error.png)

## [4/4] Selective precision: cheapest BF16-accumulation plan per error budget (28 projections in scope; calibration, then held-out prompts)

| budget | plan | acc add bits/MAC | mean KL | held-out ok |
| --- | --- | --- | --- | --- |
| loose (KL <= 0.01, flip rate <= 0.05) | selective.bf16_bf16acc_chunk16_rne+bf16_fp32acc_seq_rne.most2 | 9.15 | 4.87e-04 | True |
| moderate (KL <= 0.001, flip rate <= 0.025) | selective.bf16_bf16acc_seq_rne+bf16_fp32acc_seq_rne.most16 | 18.89 | 2.41e-04 | True |
| strict (KL <= 0.0001, flip rate <= 0) | none within budget | n/a | n/a | None |

Full result: [`mitigate/experiment_20261202T150228Z_a739c7aa/report.md`](mitigate/experiment_20261202T150228Z_a739c7aa/report.md). Equivalent command on a real model: `systolic-drift mitigate --families bf16-accumulation`. Time: 7.6 s.

![pareto_bf16-accumulation.png](mitigate/experiment_20261202T150228Z_a739c7aa/figures/pareto_bf16-accumulation.png)

## How to read this

- Section 1 compares execution paths that should compute the same function: KV-cache decode reorders the reduction, BF16 changes operand and accumulator precision.
- Section 2 checks whether a request's logits depend on what else is in the batch.
- Section 3 replaces one projection with an emulated matmul in each operand format and follows the error to the final logits.
- Section 4 keeps BF16 operands everywhere and searches accumulator plans (BF16, chunked BF16, Kahan, FP32 in the most sensitive projections). It picks the cheapest plan within each declared error budget, then re-checks it on held-out prompts.

Run `systolic-drift demo --html` for a single-file HTML version of this report, and see `docs/bring-your-own-model.md` to run the same commands on a real checkpoint.

Measured wall time on this machine: 15.3 s (not a hardware cost).
