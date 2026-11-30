# Python API

The CLI is a thin layer over these functions. The Core and Analysis modules import with NumPy only. Anything that loads a model needs PyTorch and Transformers. Layering is described in [architecture.md](architecture.md).

The examples below are not part of the test suite. Each was run against v1.0 (the model examples on SmolLM2-135M at the pinned revision). The sections marked offline need no model.

## Systolic simulator (offline)

```python
import numpy as np
from systolic_drift import (
    SystolicArraySimulator,
    SystolicConfig,
    compute_fp64_reference,
    evaluate_simulation,
)

rng = np.random.default_rng(0)
a = rng.standard_normal((16, 256)).astype(np.float32)
b = rng.standard_normal((256, 64)).astype(np.float32)

cfg = SystolicConfig(
    array_rows=16,
    array_cols=16,
    dataflow="weight_stationary",
    loop_order="K-N-M",
    input_dtype="bf16",
    acc_dtype="bf16",
)
res = SystolicArraySimulator(cfg).matmul(
    a, b
)  # engine="cycle" for the reference engine
ref_q = compute_fp64_reference(
    a, b, input_dtype="bf16"
)  # FP64 product of the quantised operands
report = evaluate_simulation(res, ref_q)
print(report.rel_l2_error, report.top1p_max_abs, res.stats.total_cycles)
```

`load_workloads(source="huggingface" | "synthetic" | "auto", seq_len=16, max_k=256, max_n=256)` returns the layer-15 `attn_q_proj` and `mlp_down_proj` workloads that the ablation uses.

## Formats and accumulators (offline)

```python
import numpy as np
from systolic_drift.accumulators import (
    HopperAccumulatorConfig,
    SequentialAccumulatorConfig,
)
from systolic_drift.emulator import EmulatorConfig, MatmulEmulator
from systolic_drift.formats import quantize_operand

rng = np.random.default_rng(0)
a = rng.standard_normal((16, 1024)).astype(np.float32)
b = (rng.standard_normal((1024, 64)) * 0.05).astype(np.float32)

q = quantize_operand(a, "mxfp4", axis=1)  # .values, .block_scales, .saturated
emu = MatmulEmulator(
    EmulatorConfig("fp8_e4m3_tensor", HopperAccumulatorConfig(promotion_interval=128))
)
res = emu.matmul(a, b)
ref_q = emu.quantized_reference(a, b)  # isolates accumulation error
accum_err = np.linalg.norm(res.output - ref_q) / np.linalg.norm(ref_q)
print(accum_err, res.stats["promotions"])

kahan = EmulatorConfig(
    "bf16", SequentialAccumulatorConfig("bf16", compensation="kahan")
)
```

| Type | Module | Purpose |
| --- | --- | --- |
| `EmulatorConfig(operand_format, accumulator, weight_format=None, weight_block_2d=False)` | `emulator` | One emulated matmul configuration |
| `HopperAccumulatorConfig` | `accumulators` | Paper-derived 14-bit FP8 accumulator with FP32 promotion |
| `SequentialAccumulatorConfig(acc_dtype, rounding, compensation, chunk_size, seed)` | `accumulators` | RNE, stochastic rounding (BF16 only), Kahan, fixed-size chunks |
| `FP64AccumulatorConfig()` | `emulator` | FP64 BLAS, isolates the operand format |
| `quantize_operand(x, fmt, axis, block_2d=False, block_size=None)` | `formats` | MXFP4, MXFP8, NVFP4, per-tensor FP8, element-wise formats |
| `matmul_cost(config, m, k, n)` | `cost` | Exact analytical counts: adder bits, state bits, promotions, storage |
| `CONFIG_SETS` | `config_sets` | The named sets behind `impact --config-set` |

## Loading a model and prompts

```python
from systolic_drift.experiment import Prompt, load_prompts_jsonl, tokenize_prompts
from systolic_drift.runtime import load_hf_model, load_tokenizer

model_id, revision = (
    "HuggingFaceTB/SmolLM2-135M",
    "93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
)
model, tok = load_hf_model(model_id, revision, "float32", "cpu")
prompts = tokenize_prompts(
    tok, [Prompt("p0", "The capital of France is")], max_seq_len=16
)
# or: tokenize_prompts(tok, load_prompts_jsonl("prompts.jsonl"), max_seq_len=32)
```

`load_hf_model` raises `UnsupportedModelError` for non-Llama models, and for projections that are not plain `nn.Linear` (quantised, LoRA or fused layers).

## Projection precision impact

```python
from systolic_drift import SystolicConfig
from systolic_drift.experiment import ExperimentSpec, NamedConfig, run_model_impact

cfg = NamedConfig(
    "bf16_bf16_os",
    SystolicConfig(16, 16, "output_stationary", "M-N-K", "bf16", "bf16"),
    "demo",
)
results = run_model_impact(
    model,
    prompts,
    ExperimentSpec(layers=(15,), projections=("down_proj",), configs=(cfg,)),
)

row = results["interventions"][0]
print(
    results["control_checks"][0]["passed"],
    row["projection_error"]["accumulation_error"]["rel_l2"],
    row["logits"]["kl_mean"],
    row["logits"]["greedy_flip_count"],
)
```

`NamedConfig` takes a `SystolicConfig` or an `EmulatorConfig`. `CONFIG_SETS["v0.4-formats"]` gives a ready tuple of configurations. `reporting.write_artifacts` writes the result directory, using a manifest from `experiment.build_manifest` (see `scripts/run_model_impact.py`).

## Batch invariance

```python
from systolic_drift.batch_invariance import BatchInvarianceSpec, run_batch_invariance

spec = BatchInvarianceSpec(
    batch_sizes=(2, 4),
    composition_batch_size=2,
    composition_sets=2,
    prefill_chunks=(1, 2),
    repeats=2,
)
res = run_batch_invariance(
    model, prompts4, spec, pad_token_id=tok.eos_token_id
)  # prompts4: at least 4 prompts
for c in res["comparisons"]:
    print(c["comparison_id"], c["bitwise_equal"], c["logit_max_abs_error"])
for a in res["attributions"]:
    print(a["comparison_id"], a["first_source_op"])
```

`batch_reporting.write_artifacts(res, manifest, output_root, exp_id)` writes the result directory, and `batch_invariance.build_batch_manifest(...)` builds its manifest.

The NumPy-only analysis functions are exported at the package root:
- `compare_request`;
- `run_to_run_check`;
- `attribute_ops`;
- `summarize_attribution`;
- `array_digest`;
- `bitwise_equal`.

## Selective precision plans

```python
import torch
from systolic_drift.accumulators import SequentialAccumulatorConfig
from systolic_drift.emulator import EmulatorConfig
from systolic_drift.experiment import NamedConfig
from systolic_drift.plans import (
    ExecutionPlan,
    ProjectionUnit,
    decoder_units,
    evaluate_plan,
)
from systolic_drift.runtime import run_forward

cheap = NamedConfig(
    "bf16_seq", EmulatorConfig("bf16", SequentialAccumulatorConfig("bf16")), "base"
)
better = NamedConfig(
    "bf16_fp32acc",
    EmulatorConfig("bf16", SequentialAccumulatorConfig("fp32")),
    "upgrade",
)

scope = decoder_units(model)  # all 210 projections of SmolLM2-135M
baseline = [run_forward(model, torch.tensor([p.input_ids])) for p in prompts]
plan = ExecutionPlan(
    "mine", base=cheap, overrides=((ProjectionUnit.of(29, "down_proj"), better),)
)
result = evaluate_plan(model, prompts, plan, scope, baseline)
```

Plans accept `EmulatorConfig` only. A `SystolicConfig` is rejected with an explicit error.

The full experiment is `mitigation.run_mitigation(...)`, with `MitigationSpec` and the families in `mitigation.V05_FAMILIES`. The default budgets are `pareto.DEFAULT_BUDGETS`.

## Log-prob conformance

```python
from systolic_drift.conformance import ConformanceSpec, ExecutionPath, run_conformance

spec = ConformanceSpec(
    reference=ExecutionPath("ref"),
    candidates=(ExecutionPath("bf16_decode", dtype="bfloat16", prefill_chunk=1),),
)
res = run_conformance(
    lambda device, dtype: load_hf_model(model_id, revision, dtype, device)[0],
    prompts,
    spec,
    generate_tokens=8,
)
print(res["comparisons"][0]["valid"], res["comparisons"][0]["summary"]["token"])
```

`run_conformance` takes a loader rather than a model, so it keeps one `(device, dtype)` model resident at a time. The metric functions (`token_logprobs`, `logprob_conformance`, `sequence_logprob_deltas`) are NumPy-only.
