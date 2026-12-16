# Serving the LM with vLLM

The LM is a standard Hugging Face causal LM, so any OpenAI-compatible server works. hvme only sends completions and parses tool calls itself.

```bash
pip install vllm "hvme[vllm]"
vllm serve namuax/hvme-lm-9b --served-model-name hvme-lm --port 8011 \
  --max-num-seqs 128 --gpu-memory-utilization 0.85
```

Point hvme at the server. `HVME_LM` (default `namuax/hvme-lm-9b`) is still used, but only to load the tokenizer:

```bash
export HVME_LM_URL=http://127.0.0.1:8011/v1
export HVME_LM_NAME=hvme-lm
export HVME_LM=namuax/hvme-lm-9b
```

```python
from hvme.providers.remote import RemoteProvider
from hvme.lm.sample import generate_tools

lm = RemoteProvider("http://127.0.0.1:8011/v1", "hvme-lm", tokenizer="namuax/hvme-lm-9b")
print(generate_tools(lm, ["<passage>\n\n<question>"], tools=True, max_new_tokens=2048)[0])
```

## hvme LM 35B

`namuax/hvme-lm-35b` is Qwen4-35B-A3B with the LoRA merged into BF16 weights (about 114 GB). Its top-level tokenizer needs `trust_remote_code`, so serve it with the Jinja-only tokenizer in `tokenizer-compat/`:

```bash
hf download namuax/hvme-lm-35b --local-dir hvme-lm-35b
vllm serve hvme-lm-35b --tokenizer hvme-lm-35b/tokenizer-compat --tokenizer-mode hf --language-model-only \
  --served-model-name hvme-lm --max-model-len 16384 --port 8011
```

hvme loads `tokenizer-compat/` by itself when it exists, so `HVME_LM` (or `tokenizer=`) can be the repo id or the downloaded folder:

```bash
export HVME_LM_URL=http://127.0.0.1:8011/v1 HVME_LM_NAME=hvme-lm HVME_LM=namuax/hvme-lm-35b
```

Qwen4 registers `<tool_call>` and `</tool_call>` as special tokens and returns tool results in a separate `tool` turn; `RemoteProvider` and `generate_tools` handle both (hvme 0.1.3 or later). The numbers in the README were measured this way with a vLLM 0.35 nightly build.

In our runs bf16 vLLM gave the same answers as Hugging Face generation on the Gym test set and was much faster. 8-bit and 4-bit bitsandbytes weights were slower than bf16 on our GPUs and lost accuracy, so we do not recommend them.
