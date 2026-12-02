"""Write a tiny, seeded Llama checkpoint directory that every model command can load offline.

    uv run python scripts/make_tiny_checkpoint.py                 # -> tiny-llama/
    uv run python scripts/make_tiny_checkpoint.py --output /tmp/tiny --seed 1

The directory is a normal Hugging Face checkpoint (``config.json``, ``model.safetensors``,
``tokenizer.json``, ``tokenizer_config.json``), so it stands in for your own model in
docs/bring-your-own-model.md:

    systolic-drift audit --model tiny-llama --candidate bf16:dtype=bfloat16

* Tokenizer: byte-level BPE trained on a small built-in corpus (the packaged prompt sets plus a
  few sentences and code lines), vocabulary 512. Byte-level, so any text tokenises without
  unknown tokens. Training is deterministic for a given corpus.
* Model: ``LlamaForCausalLM`` with 2 decoder layers, hidden size 64, MLP 128, 4 heads (2 KV),
  random weights from ``--seed`` (initializer range 0.1). It is not trained: use it to check
  that the commands run, not to draw conclusions about real models.

Peak memory is under 0.5 GB (mostly PyTorch itself) and the run takes a few seconds.
"""

import argparse
import json
from importlib import resources
from pathlib import Path

VOCAB_SIZE = 512
SPECIAL_TOKENS = ("<s>", "</s>", "<unk>")
ARCH = {
    "num_hidden_layers": 2,
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "max_position_embeddings": 256,
    "tie_word_embeddings": True,
    "initializer_range": 0.1,
    "rms_norm_eps": 1e-5,
}

EXTRA_CORPUS = (
    "The quick brown fox jumps over the lazy dog.",
    (
        "Numerical precision matters: rounding, accumulation order and batch shape all change "
        "the floating-point result of the same matrix multiplication."
    ),
    "In 1905 Albert Einstein published four papers. Light travels at about 299792 km/s.",
    "for i in range(10):\n    total = total + values[i] * weights[i]\nprint(total)",
    "import numpy as np\nx = np.zeros((4, 4), dtype=np.float32)\nreturn x @ x.T",
    "Paris is the capital of France. Berlin is the capital of Germany. Rome is in Italy.",
    (
        "Once upon a time there was a small village by the sea, and every morning the boats left "
        "the harbour before sunrise."
    ),
)


def corpus() -> list[str]:
    """Packaged prompt texts (when the package is installed) plus the built-in sentences."""
    texts: list[str] = []
    try:
        root = resources.files("systolic_drift").joinpath("data", "prompts")
        for name in ("smoke_v0_2.jsonl", "batch_v0_3.jsonl"):
            for line in root.joinpath(name).read_text(encoding="utf-8").splitlines():
                if line.strip():
                    texts.append(json.loads(line)["text"])
    except (ModuleNotFoundError, FileNotFoundError):
        pass
    return texts + list(EXTRA_CORPUS)


def build_tokenizer():  # type: ignore[no-untyped-def]
    from tokenizers import (
        Tokenizer,
        decoders,
        models,
        pre_tokenizers,
        processors,
        trainers,
    )
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        special_tokens=list(SPECIAL_TOKENS),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(corpus(), trainer=trainer)
    tok.post_processor = processors.TemplateProcessing(
        single="<s> $A", special_tokens=[("<s>", tok.token_to_id("<s>"))]
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
        pad_token="</s>",
    )


def make_checkpoint(output: Path, seed: int = 0) -> Path:
    """Write the tokenizer and the seeded random-weight model into ``output``; return it."""
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    tokenizer = build_tokenizer()
    tokenizer.save_pretrained(output)
    cfg = LlamaConfig(
        vocab_size=len(tokenizer),
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        **ARCH,
    )
    torch.manual_seed(seed)
    model = LlamaForCausalLM(cfg).eval()
    model.save_pretrained(output)
    return output


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--output", type=Path, default=Path("tiny-llama"))
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    out = make_checkpoint(args.output, args.seed)
    files = sorted(f.name for f in out.iterdir())
    print(f"Wrote {out} ({', '.join(files)})")
    print(f"Try: systolic-drift audit --model {out} --candidate bf16:dtype=bfloat16")


if __name__ == "__main__":
    main()
