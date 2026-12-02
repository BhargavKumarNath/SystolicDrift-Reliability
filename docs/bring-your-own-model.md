# Bring your own model

SystolicDrift measures how arithmetic choices (operand format, accumulator precision, reduction order, batch shape, execution path) change the numerics of LLM inference. All arithmetic is software emulation on CPU or MPS. No result is a hardware measurement.

This guide runs every model command (`audit`, `batch-audit`, `impact`, `mitigate`) on your own checkpoint: a local directory or a Hugging Face Hub id. Every command below was run against the tiny checkpoint that `scripts/make_tiny_checkpoint.py` writes, and the Hub examples against `HuggingFaceTB/SmolLM2-135M`.

To see the whole method first without any model, run `systolic-drift demo`.

## Supported models

| Requirement | What is checked | If it fails |
| --- | --- | --- |
| Hugging Face causal LM loadable with `AutoModelForCausalLM.from_pretrained` and `AutoTokenizer.from_pretrained` | Loading | `error: Could not load '<id>'. Check the id, your network, or pass a local checkpoint directory.` |
| `config.model_type == "llama"` | Right after loading | `error: model_type 'gpt2' is not supported; supported: ('llama',). Other architectures need an explicitly tested adapter.` (`UnsupportedModelError`) |
| Decoder layers at `model.model.layers` (a `ModuleList`) | Right after loading | `UnsupportedModelError` |
| Each projection is a plain `torch.nn.Linear` at an explicit path | When a projection is used | `UnsupportedModelError` naming the module |

Projections are found by these explicit module paths, never by name matching:

```text
model.model.layers[i].self_attn.{q_proj, k_proj, v_proj, o_proj}
model.model.layers[i].mlp.{gate_proj, up_proj, down_proj}
```

What this means in practice:
- Checkpoints whose `config.json` says `"model_type": "llama"` work. Examples are SmolLM and SmolLM2, TinyLlama, Llama 2 and Llama 3, and fine-tunes of them.
- Architectures with a similar layout but a different `model_type` (Mistral, Qwen2, Gemma, Phi) are rejected. They are not verified, and the hidden-state and hook semantics were tested only on Llama.
- Quantized checkpoints (GPTQ, AWQ, bitsandbytes) replace `nn.Linear` with other modules and are rejected when a projection is resolved. Load the full-precision weights instead.
- `--dtype` is `float32`, `bfloat16` or `float16`. Emulated projections are validated only on a `float32` model.

## A local checkpoint to practise on

`scripts/make_tiny_checkpoint.py` writes a tiny seeded Llama checkpoint with a trained byte-level BPE tokenizer (vocabulary 512): 2 decoder layers, hidden size 64, random weights. It takes a few seconds and needs no network.

```bash
uv run python scripts/make_tiny_checkpoint.py --output tiny-llama
# Wrote tiny-llama (config.json, generation_config.json, model.safetensors, tokenizer.json, tokenizer_config.json)
```

Its weights are random, so it shows that the commands run and what they write. It says nothing about real models. Replace `tiny-llama` with your own checkpoint directory in every command below. A checkpoint directory needs `config.json`, the weights (`model.safetensors` or `pytorch_model.bin`), and the tokenizer files.

## Worked examples

Each command writes `<output-root>/experiment_<UTC time>_<hash>/` and prints its path. Start with `report.md` in that directory, or add `--html` for a single self-contained `report.html`.

For a Hub id, pin `--revision` to a commit so the run is reproducible. Without it, the current `main` is used, and the resolved commit is still recorded in `manifest.json`. A local directory has no revision.

### audit: does an execution path change the log-probabilities?

```bash
# Local checkpoint
systolic-drift audit --model tiny-llama --generate-tokens 8 \
    --candidate decode:prefill=1 --candidate bf16:dtype=bfloat16 \
    --output-root out/audit

# Hub id
systolic-drift audit --model HuggingFaceTB/SmolLM2-135M \
    --revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2 --generate-tokens 8 \
    --candidate decode:prefill=1 --candidate bf16:dtype=bfloat16 \
    --output-root out/audit
```

Each `--candidate` is a path, `[LABEL:]key=value,...`, compared with the FP32 full-forward reference. The keys are `device`, `dtype`, `prefill` and `emulate`. On a Mac, add `--candidate mps:device=mps`. The output lists `max|delta|` and the importance-ratio range per candidate. The run exits 1 if a path was not run-to-run deterministic.

### batch-audit: does a request's output depend on its batch?

```bash
systolic-drift batch-audit --model tiny-llama --output-root out/batch

systolic-drift batch-audit --model HuggingFaceTB/SmolLM2-135M \
    --revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2 --output-root out/batch
```

This compares each prompt alone with the same prompt across batch size, order, padding, composition and chunked prefill. It needs at least 8 prompts for the default batch sizes, or pass smaller `--batch-sizes`.

### impact: how far does one projection's arithmetic error travel?

```bash
systolic-drift impact --model tiny-llama --config-set v0.4-formats \
    --projections q_proj,down_proj --output-root out/impact

systolic-drift impact --model HuggingFaceTB/SmolLM2-135M \
    --revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2 \
    --config-set v0.4-formats --layers 0 --projections down_proj --output-root out/impact
```

This replaces one projection at a time with an emulated matmul and measures the final logits. Without `--layers`, the first, middle and last layers of your model are used. `systolic-drift configs` lists the configuration sets and labels.

### mitigate: what is the cheapest plan within an error budget?

```bash
systolic-drift mitigate --model tiny-llama --families bf16-accumulation \
    --output-root out/mitigate

systolic-drift mitigate --model HuggingFaceTB/SmolLM2-135M \
    --revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2 \
    --families weight-format --layers 0,29 --output-root out/mitigate
```

Each plan replaces every projection in scope at once. `--layers` and `--projections` restrict the scope, and the report then says `PARTIAL coverage`. `--budget LABEL:MAX_KL_MEAN:MAX_FLIP_RATE` replaces the default budgets. The full default run (three families, every projection) of a 135M model takes about 32 minutes on an M1, so start with one family.

### After a run

```bash
systolic-drift report out/audit/experiment_<id>                  # one self-contained HTML file
systolic-drift reproduce out/audit/experiment_<id> --diff        # re-run from manifest.json, compare CSVs
```

## Custom prompts

Every model command takes `--prompts FILE`, and `mitigate` also takes `--holdout-prompts FILE`. A prompt file is JSON Lines. Each line is an object with a unique string `id` and a non-empty string `text`. Other keys are ignored and blank lines are skipped.

This is the packaged `smoke_v0_2.jsonl` (the default for `impact` and the `mitigate` calibration set):

```json
{"id": "factual_capitals", "text": "The capital of France is Paris, and the capital of Germany is"}
{"id": "code_fibonacci", "text": "def fibonacci(n):\n    if n < 2:\n        return n\n    return fibonacci(n - 1) +"}
{"id": "science_boiling", "text": "Water boils at 100 degrees Celsius at sea level. At higher altitudes, the boiling point is"}
{"id": "narrative_village", "text": "Once upon a time, in a small village by the sea, there lived an old fisherman who"}
```

```bash
systolic-drift impact --model tiny-llama --prompts my_prompts.jsonl --max-seq-len 64 \
    --output-root out/impact
```

Each prompt is tokenised on its own, with the model's special tokens and no padding, then truncated to `--max-seq-len` tokens (default 32). Raw text is written to `manifest.json` only with `--store-prompt-text`. Prompt ids, text hashes and token ids are always recorded.

| Command | Minimum prompts |
| --- | --- |
| `audit`, `impact` | 1 |
| `mitigate` | 1 calibration prompt. Held-out prompts that share an id or text with the calibration set are dropped |
| `batch-audit` | the largest of `--batch-sizes`, `--order-batch-size` and `--composition-batch-size` (8 by default) |

## Memory and time

These are the canonical runs on an Apple M1 (8 GB, CPU, FP32 SmolLM2-135M), from [getting-started.md](getting-started.md#time-and-memory-per-experiment):

| Command | Default workload | Wall time | Peak memory |
| --- | --- | ---: | ---: |
| `impact` | 60 interventions (3 layers x 4 projections x 5 configs) | 38 s | 1.1 GB |
| `batch-audit` | 114 contexts, 132 comparisons | 50 s | 1.4 GB |
| `audit` (canonical 10 candidates, 2 emulated, 3 on MPS) | 8 prompts + 16 tokens | 243 s | 2.2 GB (2.6 to 2.7 GB on CPU-only runs) |
| `mitigate` | 3 families, all 210 projections | 32 min | 1.8 GB |

How these scale to your model:
- **Memory** is roughly the FP32 weights (4 bytes per parameter; 0.54 GB for 135M) plus PyTorch itself and host copies of logits and hidden states. `audit` holds one model at a time, even with several dtypes or devices. Treat the table as a floor and expect peak memory to grow roughly in proportion to the parameter count. On an 8 GB machine, models up to a few hundred million parameters in FP32 are practical. Above about 1B parameters, FP32 runs will swap.
- **Time** is dominated by the NumPy emulator for emulated projections, which grows with sequence length x input width x output width per projection. Non-emulated paths (`batch-audit`, `audit` without `emulate=`) run at PyTorch speed.
- **Larger vocabularies** cost host memory in `audit`. `--max-host-logit-elements` (default 64M float32 values, 256 MB) stops the run before it starts if the reference logits would not fit.

Limits that fail fast before the model runs: `impact --max-interventions` (64), `batch-audit --max-batch-tokens` (1024), `mitigate --max-plans` (96) and `audit --max-host-logit-elements`. Lower `--max-seq-len`, narrow `--layers`/`--projections`, or pick fewer configs or families to get under them.

## Troubleshooting

| Message or symptom | Cause | Fix |
| --- | --- | --- |
| `error: Could not load '<id>'. Check the id, your network, or pass a local checkpoint directory.` | Wrong id or path, no network for a Hub id, a revision that does not exist, or missing tokenizer files | Check the path (`ls <dir>/config.json`), run once with network to fill the Hub cache, or run with `--debug` for the underlying exception |
| `error: model_type '<type>' is not supported; supported: ('llama',).` | The checkpoint is not a Llama-family model | Use a Llama-architecture checkpoint. Other architectures need a tested adapter in `systolic_drift/runtime.py` |
| `error: '<module>' is <Class>, not a plain torch.nn.Linear` (`UnsupportedModelError`) | A quantized or patched checkpoint | Load the unquantized weights |
| `error: Layers [5] out of range [0, 1]: the model has 2 decoder layers, valid values are 0 to 1` | `--layers` was copied from a larger model | Use indices valid for your model, or omit `--layers` |
| `error: 2 prompts cannot fill a batch of 8 distinct requests` | Too few prompts for `batch-audit` | Add prompts, or pass e.g. `--batch-sizes 2 --order-batch-size 2 --composition-batch-size 2` |
| `error: <file>: duplicate prompt ids` / `error: <file>:1: each record needs a non-empty string 'text'` | Malformed prompt file | Fix the JSONL. Each line needs a unique `id` and a non-empty `text` |
| `error: 27 plans exceed max_plans=10; narrow the families or raise the limit explicitly` | Too many `mitigate` plans for the limit | `--families <one>`, or raise `--max-plans` if you have the time |
| `error: device='mps' requested but torch.backends.mps.is_available() is False` | No Apple GPU, or PyTorch without MPS | Use `--device cpu`. CUDA is never used |
| `audit` exits 1 and a comparison is `valid=False` | A path was not bitwise deterministic across two runs | Read section 2 of `report.md`. Do not interpret that candidate. On CPU, leave deterministic algorithms on (the default) |
| `batch-audit` prints `pad id 0` | The tokenizer defines neither a pad nor an EOS token, so token 0 pads | Pass `--pad-token-id <id>` with a token your model treats as padding |
| `transformers` warnings about `bos_token_id` or `eos_token_id` outside the vocabulary | The checkpoint's `config.json` and tokenizer disagree | Fix `config.json`. The run continues, but greedy continuations may stop being meaningful |
| Swap grows past 2 GB (`sysctl vm.swapusage`) | The model is too large for FP32 on this machine | Stop. Narrow the scope, shorten `--max-seq-len`, or use a smaller model |

Add `--debug` (or set `SYSTOLIC_DRIFT_DEBUG=1`) to any command to see the full traceback instead of the one-line `error:`.
