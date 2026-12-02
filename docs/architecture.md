# Architecture

SystolicDrift has two halves:
- a NumPy numerical Core that emulates arithmetic;
- a PyTorch runtime that splices emulated results into a real Hugging Face model through forward hooks.

Everything an experiment measures is compared against a control run on the same backend, and is gated on bitwise run-to-run determinism.

## Layers

| Layer | Modules (`src/systolic_drift/`) | Depends on |
| --- | --- | --- |
| Core: arithmetic and cost | `dtypes`, `tiling`, `simulator`, `formats`, `accumulators`, `emulator`, `cost`, `tensors`, `arithmetic_study` | NumPy |
| Analysis: metrics | `metrics`, `model_metrics`, `invariance`, `pareto` | NumPy |
| Runtime: models, hooks, experiments | `runtime`, `intervention`, `batching`, `tracing`, `experiment`, `batch_invariance`, `plans`, `mitigation`, `conformance`, `config_sets` | PyTorch, Transformers |
| Reporting and CLI | `reporting`, `batch_reporting`, `mitigation_reporting`, `conformance_reporting`, `cli/` | Matplotlib (figures only) |
| HTML report | `html_report` (`cli/report.py`, `--html`) | Standard library only. It reads result directories, never models |

`tests/test_architecture.py` enforces the boundary. Every Core and Analysis module, the CLI entry point, `html_report`, `cli/report.py` and `cli/demo.py` must import without PyTorch, Transformers or Matplotlib. `demo` imports the model stack only when it runs.

## Data flow

```text
 prompts.jsonl ──► tokenize_prompts ──► token ids (manifest) ─────────────────────────┐
                                                                                       ▼
 HF checkpoint ──► runtime.load_hf_model ──► Llama model (cpu|mps, fp32|bf16|fp16)
                     │ rejects non-Llama and non-nn.Linear projections                 │
                     ▼                                                                 │
          ┌──────────────────────────── PyTorch forward ─────────────────────────────┐ │
          │ embed ─► [ layer i: norm ─► q/k/v_proj ─► attention ─► o_proj ─► norm ─►  │ │
          │            gate/up_proj ─► act ─► down_proj ] x 30 ─► norm ─► lm_head     │ │
          └───────────────────────▲──────────────────────────────────▲──────────────┘ │
                                  │ forward hook on nn.Linear         │ read-only tracer
           intervention.LinearIntervention                tracing.LlamaOpTracer        │
             x (device) ─► host fp32 ─► Core ─► cast ─► device ─► + bias               │
                                         │                                             │
              ┌──────────────────────────┴───────────────────────┐                     │
              │ Core (NumPy)                                     │                     │
              │  SystolicArraySimulator   (cycle | vectorized)   │                     │
              │  MatmulEmulator = quantize_operand + accumulator │                     │
              │  cost.matmul_cost (analytical counts)            │                     │
              └──────────────────────────────────────────────────┘                     │
                                                                                       ▼
 logits, hidden states ──► model_metrics / invariance / pareto ──► *_reporting ──► experiment_<ts>_<hash>/
                            (KL, flips, log-prob deltas, bitwise digests, frontiers)    manifest.json, CSVs, report.md
```

The model is always the behavioural reference. Emulation replaces only the decoder projections a run selects. Attention score and value products, softmax, RMSNorm, RoPE, embeddings and the LM head always run in the backend.

## Systolic simulator

`simulator.SystolicArraySimulator(config, engine="vectorized" | "cycle")` takes a `SystolicConfig`:
- array rows and columns;
- `weight_stationary` or `output_stationary`;
- loop order `M-N-K`, `K-M-N` or `K-N-M`;
- input dtype and accumulator dtype;
- optional tile sizes and FMA.

Operands are quantised once, and every PE multiply and add is rounded in the accumulator dtype with IEEE round-to-nearest-even (`dtypes.mac_step`).

The two engines compute identical arithmetic:

| Engine | How | Use |
| --- | --- | --- |
| `cycle` | Steps the PE grid one cycle at a time | Specification and reference |
| `vectorized` (default) | Applies the same per-element rounding sequence as whole-array NumPy ops, one k at a time, in blocks of at most 4M partial sums. Cycle counters come from a closed form over the tile schedule | 70x to 86x faster per call |

The rounding sequence is fixed by dataflow and loop order:
- **Weight-stationary, and output-stationary `K-M-N` / `K-N-M`:** within a K tile, `s = cast(s + cast(a_k * b_k))` from `+0` in ascending k. Across tiles, `c = cast(c + s_tile)` in ascending tile order.
- **Output-stationary `M-N-K`:** one sequential sum over the whole K dimension.
- **Pipeline bubbles and padded edge PEs:** they add exact `+0`, or are discarded.

`tests/test_simulator_engines.py` checks bitwise parity of outputs and every counter, using `uint` views so `-0` and NaN payloads count. It covers:
- every dataflow, loop order and dtype;
- FMA on and off;
- edge geometries;
- special values: inf, NaN, signed zero, subnormals, FP16 overflow, `inf * 0`.

Cycle accounting is idealised: wavefront, preload and drain only. There is no memory system and no double buffering.

## Emulator

`emulator.MatmulEmulator(EmulatorConfig(operand_format, accumulator, weight_format=None, weight_block_2d=False))` splits a matmul into two independent choices:

```text
qa  = quantize_operand(A, fmt_a, axis=1)        # blocks along K
qb  = quantize_operand(B, fmt_b, axis=0)        # blocks along K, or 16x16 for NVFP4 2D weights
acc = accumulator(qa.values, qb.values)          # sums exact products
C   = acc * (qa.global_scale * qb.global_scale)  # per-tensor scales applied once
```

For every supported format, `values` (element times block scale) is exact in float32, so the accumulator only ever sees exact products.

| Accumulator | Module | Model |
| --- | --- | --- |
| `FP64AccumulatorConfig` | `emulator` | FP64 BLAS. Isolates the operand format |
| `SequentialAccumulatorConfig` | `accumulators` | K-order sum rounded after every multiply and add. Supports RNE, stochastic rounding (BF16), Kahan compensation and fixed-size chunks. With RNE and no compensation it is bitwise identical to the output-stationary systolic schedules |
| `HopperAccumulatorConfig` | `accumulators` | Paper-derived: 32-product alignment, 14-bit truncation, FP32 promotion every `N_C`. Unstated details are parameters (see [methods/arithmetic-formats.md](methods/arithmetic-formats.md)) |
| `SystolicConfig` | `simulator` | The cycle model as an accumulator, with `input_dtype="fp32"` because operands are already quantised |

`cost.matmul_cost(config, m, k, n)` returns exact analytical counts:
- adder significand bits;
- accumulator state bits;
- FP32 promotion adds;
- weight storage bits including scales;
- random bits.

These are not cycles, energy or area.

## Projection replacement contract

`intervention.LinearIntervention` is a forward hook on one `nn.Linear` with weight `W (N, K)` and bias `b`:

1. `A = x.reshape(-1, K)`, copied to host and upcast to float32 (exact for fp32, bf16 and fp16).
2. `B = W.T`, a contiguous host copy, made once per hook.
3. `C = core.matmul(A, B)`. `quantize_inputs=False` is rejected because it would silently ignore the input dtype.
4. `C` is cast to the module dtype (one RNE rounding if the accumulator is wider), moved to the module device and reshaped to `[..., N]`.
5. The bias is added once, after step 4, on the device. The Core never sees it.

Control mode copies the module's own output to host and back through steps 4 and 5. It must reproduce the baseline bitwise, or interventions are recorded as `skipped`. The hook raises if autograd is tracking the call.

`plans.ExecutionPlan` installs one such hook on every projection in scope, each with its own `EmulatorConfig`. A one-unit plan reproduces the single-projection experiment exactly (`tests/test_plans.py`).

## Execution contexts

`batching` builds the contexts that batch invariance and conformance compare:
- **Positions:** `position_ids` are always explicit, `0 .. T-1` for real tokens whatever the padding side. transformers 5.x derives default positions from `arange(L)`, which would shift RoPE under left padding.
- **Mask:** an attention mask is passed only when the batch has padding or the context asks for one.
- **Chunked prefill:** uses a `DynamicCache` with explicit positions per chunk. The cache keyword is read from the model's `forward` signature (`cache` or `past_key_values`). After prefill the cache must hold exactly `T` tokens, otherwise the run raises. This guard exists because an unknown keyword is swallowed by `**kwargs`, and every chunk would run without its prefix.

`tracing.LlamaOpTracer` copies one request's rows out of every module with read-only hooks. `llama_op_graph` adds the non-module operations: `attention_core`, `mlp_act` and the two residual adds. Traced logits must equal untraced logits bitwise.

## Reproducibility

- Every result directory carries a `manifest.json` with:
  - the resolved model revision and library versions;
  - device, threads and the deterministic flag;
  - prompt ids, hashes and token ids;
  - the full spec and the invocation;
  - git state.
- `systolic-drift reproduce` rebuilds the command from the manifest. `diff` compares CSVs with explicit tolerances.
- Numerical error, simulated cycles, analytical cost and measured wall-clock time use separate column prefixes and are never combined.

## Design decisions

| Decision | Reason | Evidence |
| --- | --- | --- |
| NumPy emulation, no native kernels | After the vectorised engine and partition-based top-k, the emulator is 48% of the slowest experiment, so a native kernel is capped below 2x by Amdahl's law | [findings/performance.md](findings/performance.md) |
| Keep the cycle engine | It is the readable specification the fast engine is tested against | `tests/test_simulator_engines.py` |
| Explicit Llama module paths, not fuzzy matching | A wrong match would silently emulate the wrong layer | `runtime.resolve_projection`, `UnsupportedModelError` |
| Bitwise controls before any metric | A measurement is only attributable if the hook itself changes nothing | Control and determinism checks in every `summary.json` |
| Selection among evaluated plans only | Plan quality is measured end to end, never predicted from single-projection sensitivities | [methods/selective-precision.md](methods/selective-precision.md) |

## Supported scope

| Area | Supported (tested) | Not supported |
| --- | --- | --- |
| Models | Hugging Face Llama-family decoders (`model_type == "llama"`) with plain `nn.Linear` projections, from the Hub or a local directory. Verified on SmolLM2-135M | Other architectures raise `UnsupportedModelError`. Quantised, LoRA or fused linear layers are rejected |
| Devices | `cpu`, `mps` | CUDA, MLX, vLLM |
| Model dtypes | `float32` (validated); `bfloat16`, `float16` as audit paths | Emulated projections inside non-float32 models |
| Evaluation | Teacher-forced next-token logits; greedy continuations for `audit` | Sampled generation, task metrics, training, gradients |
| Hardware | Software emulation of published rules, analytical cost, simulated cycles | Nothing is validated against Hopper, Blackwell or any accelerator |

## Not implemented

These were considered and deferred. Each would need new validation.

- **Arithmetic:**
  - MXFP6, MXINT8;
  - NVFP4 stochastic rounding and random Hadamard transform;
  - DeepSeek-style fine-grained FP8 scaling with scale multiplication at promotion;
  - accumulator range and overflow in the Hopper-inspired model;
  - Neumaier summation;
  - stochastic rounding for FP16 and FP32 accumulators.
- **Model scope:**
  - architectures other than Llama;
  - emulating attention products;
  - larger models within 8 GB.
- **Evaluation:**
  - free-running generation divergence;
  - with and without BOS;
  - per-position propagation normalisation;
  - task metrics.
- **Batch invariance:**
  - batched chunked prefill and decode-time batching;
  - bf16/fp16 invariance;
  - per-layer source isolation;
  - splitting `attention_core` into RoPE and SDPA;
  - thread count and attention implementation as explicit dimensions.
- **Selective precision:**
  - search beyond top-k (greedy or knapsack over units);
  - interaction-aware ranking;
  - combined strategies;
  - per-layer chunk sizes;
  - an energy or area cost model with stated sources;
  - larger calibration and held-out sets.
- **Conformance:**
  - sampled and batched rollouts;
  - larger models;
  - MLX as a validated backend.
- **Performance:** a Rust (PyO3) `sequential_matmul`, if experiments grow past the current Amdahl bound.
