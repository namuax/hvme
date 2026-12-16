# hvme

**Verifiable causal graphs + a tool-using causal reasoning LLM + a symbolic causal engine, behind one orchestrator and an MCP server.**

[English](https://github.com/namuax/hvme/blob/main/README.md) · [한국어](https://github.com/namuax/hvme/blob/main/README.ko.md)

> Status: v0.1.4. Model weights are on Hugging Face (see [Models](https://github.com/namuax/hvme#models)).

hvme turns tables and documents into a causal DAG (HCG, *Hvme Causal Graph*), checks the DAG against the data, and answers causal questions with numbers that come from a symbolic engine rather than from the language model's guess. A small LLM is trained to translate a question into engine calls and to read the result back; a single-pass judge routes easy questions and calibrates confidence.

## What is different

Ask a plain LLM "If we raise the ad budget, do sales go up?" and you get a fluent answer with no number and no check. hvme answers the same question like this:

1. builds a graph from the data and the documents (every edge carries its evidence: data test, text, LLM prior),
2. tests the graph against the data (local Markov conditions, permutation test, edge tests),
3. identifies the effect (backdoor / front-door / IV / ID algorithm) and estimates it with a bootstrap interval,
4. runs refutation tests and, if an experiment exists, checks the estimate against it,
5. explains the answer with the causal paths and the assumptions it relied on.

```
strategy: backdoor
answer:   광고비를 1로 바꾸면 매출=1일 확률이 +0.211 (95% 구간 +0.185 ~ +0.241)만큼 달라진다. 즉 광고비는 매출을 높인다.
```
(output of `examples/01_quickstart.py`; the demo scenario is in Korean, English questions work the same way)

## Install

```bash
pip install hvme                 # core: graph, engine, validation, Gym (CPU only)
pip install "hvme[mcp]"          # MCP server (hvme-mcp)
pip install "hvme[hf]"           # local Hugging Face models (torch, transformers)
pip install "hvme[vllm]"         # client for an OpenAI-compatible server such as vLLM
pip install "hvme[bench]"        # benchmark extras (pgmpy)
```

From source:

```bash
git clone https://github.com/namuax/hvme && cd hvme
pip install -e ".[dev,mcp,bench]"
pytest -q --ignore=tests/test_fast_torch.py
```

Data, models and results live under `HVME_HOME` (default: the repository root).

## Quick start

No GPU and no LLM needed. The example generates a synthetic marketing scenario (observational data, an experiment and twelve documents from a known DAG) and uses a text oracle in place of the LLM:

```bash
HVME_HOME=./hvme_work python examples/01_quickstart.py
```

```python
from hvme import api

api.validate_run("marketing", "data.csv")                               # does the graph survive the data?
api.engine_identify("marketing", "ad_spend", "sales", "data.csv")       # -> backdoor
api.engine_estimate("marketing", "data.csv", "ad_spend", "sales")       # ATE with a bootstrap CI
api.engine_counterfactual("marketing", "data.csv", "ad_spend", "sales", "nie", ["web_traffic"])
api.ask("광고비를 늘리면 매출이 오르는가?", "marketing", "data.csv")
```

Examples: [`01_quickstart.py`](https://github.com/namuax/hvme/blob/main/examples/01_quickstart.py) (full chain, no GPU) · [`02_graph_from_table.py`](https://github.com/namuax/hvme/blob/main/examples/02_graph_from_table.py) · [`03_gym_generate.py`](https://github.com/namuax/hvme/blob/main/examples/03_gym_generate.py) · [MCP setup](https://github.com/namuax/hvme/blob/main/examples/04_mcp_server.md) · [vLLM serving](https://github.com/namuax/hvme/blob/main/examples/05_serve_vllm.md)

MCP server (17 tools: `graph_*`, `validate_run`, `engine_*`, `ask`, `fast_*`, `classify_question`, `lm_verify`, `ask_v1`):

```bash
hvme-mcp
```

Serving the LLM with vLLM and pointing hvme at it:

```bash
vllm serve namuax/hvme-lm-9b --served-model-name hvme-lm --port 8011
HVME_LM_URL=http://127.0.0.1:8011/v1 python -c "from hvme import api; print(api.ask_v1('...', 'marketing', 'data.csv'))"
```

The 35B model (about 114 GB in BF16) is served the same way; use its Jinja-only tokenizer in `tokenizer-compat/`. `HVME_LM=namuax/hvme-lm-35b` picks that folder automatically:

```bash
hf download namuax/hvme-lm-35b --local-dir hvme-lm-35b
vllm serve hvme-lm-35b --tokenizer hvme-lm-35b/tokenizer-compat --tokenizer-mode hf --language-model-only \
  --served-model-name hvme-lm --port 8011
HVME_LM_URL=http://127.0.0.1:8011/v1 HVME_LM=namuax/hvme-lm-35b python -c "from hvme import api; print(api.ask_v1('...', 'marketing', 'data.csv'))"
```

## Results

Measured on our own runs; the raw numbers are in [`bench/`](https://github.com/namuax/hvme/tree/main/bench/). The 9B model is Qwen3.5-9B fine-tuned with LoRA on engine-verified tool trajectories (tool mode: the model calls the engine). The base model answers without tools.

| Benchmark | Base Qwen3.5-9B (no tools) | hvme 9B |
|---|---|---|
| CaLM-lite (45 English tasks × 30) | 51.0 | **91.8** |
| CauGym (6 sets × 7 types × 15) | 31.3 | **75.7** |
| Target metric (mean of the two above) | 41.1 | **83.7** |
| CLadder 150 (base: CausalCoT 8k, hvme: tool mode) | 86.7 | **90.0** |
| Corr2Cause (300, F1) | — | **0.923** |
| KoCLadder (528, Korean, machine-translated, mean of 3 runs) | — | 0.787 (English same items 0.917) |
| KoCorr2Cause (1,157, Korean, machine-translated) | — | 0.976 (English 0.976) |

Single-pass judge (Qwen3.5-4B, one forward pass, calibrated): CLadder 600 0.843, CauGym yes/no 2,500 0.751. Rung router: CLadder Rung 0.997, KoCLadder Rung 0.987.

General ability is kept: MATH-500 and KMMLU stay within about 1 point of the base model.

### hvme LM 35B

Qwen4-35B-A3B fine-tuned the same way (LoRA on engine-verified tool trajectories) and merged into BF16 weights. All three models below were measured with the same tool-calling harness at temperature 0; hvme 35B is the mean of three training seeds. This harness uses a different Korean set (KoCLadder 501, CLadder-style items built for hvme and checked automatically) and reports Corr2Cause accuracy, so the 9B numbers differ slightly from the table above.

| Benchmark | Qwen4-35B-A3B (same tools) | hvme 9B | hvme 35B |
|---|---|---|---|
| CaLM-lite, tools only for graph and probability tasks | 79.9 | **91.6** | 89.6 |
| CaLM-lite, tools for every task | 86.1 | 85.9 | **88.9** |
| CauGym (6 sets × 7 types × 15) | 66.2 | 75.6 | **77.1** |
| CLadder 150 | 86.0 | 90.0 | **91.8** |
| Corr2Cause 300 (accuracy) | 0.980 | 0.980 | 0.980 |
| KoCLadder 501, Korean / English | 0.840 / 0.880 | 0.828 / **0.920** | **0.866** / 0.918 |
| KMMLU 900 | 70.8 | 66.7 | **71.7** |
| Gym v3 test 520 | 0.948 | 0.988 | **0.997** |

hvme 35B is ahead of the 9B model on most benchmarks and keeps the base model's general Korean ability (KMMLU). It is slightly behind on CaLM-lite when only graph and probability tasks get tools: common-sense causal questions answered without tools are its weakest area. Raw numbers: [`bench/lm_35b.json`](https://github.com/namuax/hvme/blob/main/bench/lm_35b.json).

Caveats: the Korean sets are machine translations that passed automatic checks (numbers, back-translation polarity, comparison order) and have not been reviewed by people yet. Single training runs differ by up to about 8 items on CLadder 150 and 2 points on KMMLU; smaller gaps are noise. One KoCLadder run moves by up to about 3 points between vLLM runs, so the table gives the mean of three.

## How it works

![How hvme answers a causal question](https://raw.githubusercontent.com/namuax/hvme/main/assets/architecture.svg)

More: [architecture](https://github.com/namuax/hvme/blob/main/docs/architecture.md) · [HCG format](https://github.com/namuax/hvme/blob/main/docs/hcg.md) · [engine](https://github.com/namuax/hvme/blob/main/docs/engine.md) · [LM tools](https://github.com/namuax/hvme/blob/main/docs/tools.md) · [training](https://github.com/namuax/hvme/blob/main/docs/training.md) · [evaluation](https://github.com/namuax/hvme/blob/main/docs/evaluation.md)

| Package | Role |
|---|---|
| `hvme.graph` | HCG schema; table → HCG (PC with background knowledge, LLM pairwise direction, bootstrap); text → HCG (extraction, normalisation, cross-document aggregation) |
| `hvme.validate` | DAG checks: cycles and time order, conditional-independence tests, permutation test, edge tests, experiment comparison |
| `hvme.engine` | d-separation, identification (backdoor, O-set, front-door, IV, ID), binary and linear SCMs, estimation, refutation, causal discovery over Markov equivalence classes |
| `hvme.gym` | Question generator whose answers are computed by the engine (associational, interventional, counterfactual, structural), English and Korean |
| `hvme.lm` | Tool definitions, trajectories, SFT/GRPO training, sampling with engine calls |
| `hvme.fast` | Single-pass judge (yes/no, choice, score), temperature calibration, routing to a larger model when unsure |
| `hvme.orchestrator` | Question analysis → graph → validation → identification → estimation → refutation → explanation |
| `hvme.mcp`, `hvme.api` | MCP server and the path-based API it wraps |
| `skills/` | Nine agent skills built on the MCP tools |

## Models

| Model | Base | Use | Hugging Face |
|---|---|---|---|
| hvme LM 9B | Qwen3.5-9B | main reasoning model (tool mode) | [`namuax/hvme-lm-9b`](https://huggingface.co/namuax/hvme-lm-9b) |
| hvme LM 35B | Qwen4-35B-A3B | larger reasoning model (tool mode), BF16, serve with vLLM | [`namuax/hvme-lm-35b`](https://huggingface.co/namuax/hvme-lm-35b) |
| hvme LM 4B | Qwen3.5-4B | light model | [`namuax/hvme-lm-4b`](https://huggingface.co/namuax/hvme-lm-4b) |
| hvme Fast 4B | Qwen3.5-4B | single-pass judge | [`namuax/hvme-fast-4b`](https://huggingface.co/namuax/hvme-fast-4b) |
| hvme Router 4B | Qwen3.5-4B | Rung classifier (English and Korean) | [`namuax/hvme-router-4b`](https://huggingface.co/namuax/hvme-router-4b) |

Also released, but not used by the API: chain-of-thought models that answer causal yes/no questions without tools, [`namuax/hvme-cot-122b-lora`](https://huggingface.co/namuax/hvme-cot-122b-lora) and [`namuax/hvme-cot-397b-lora`](https://huggingface.co/namuax/hvme-cot-397b-lora) (LoRA adapters for Qwen3.5-122B-A10B and Qwen3.5-397B-A17B-FP8), and [`namuax/hvme-core-1.5b`](https://huggingface.co/namuax/hvme-core-1.5b), a 1.5B model trained from scratch.

Everything except `api.ask_v1`, `fast_*`, `classify_question` and `lm_verify` runs without the weights. Those four download the models above on first use (`pip install "hvme[hf]"`, a GPU recommended). Set `HVME_FAST`, `HVME_ROUTER` or `HVME_LM` to another repo id or a local folder to override.

## Reproducing

- Benchmarks are not redistributed. `hvme.bench.datasets` downloads CLadder, Corr2Cause, CauGym, MATH-500 and KMMLU from their original sources.
- Training questions come from the Gym generators (`hvme.gym`), so every label is computed by the engine. Benchmark items are never used for training.
- Notebooks `notebooks/01–09` walk through the schema, engine, Gym, validation, graph construction and the single-pass judge. They are stored without outputs.

## Limitations

- The engine works on binary and linear SCMs. Other mechanisms need a different estimator.
- The LM still fails to translate some free-form passages into engine arguments (most remaining CLadder and CauGym errors are "no answer").
- Korean performance trails English by about 13 points on KoCLadder (0.787 vs 0.917 on the same items).
- Graphs from text depend on the extraction LLM. Edges that only an LLM prior supports are marked as such and should be checked.

## License

Code is released under the [Apache License 2.0](https://github.com/namuax/hvme/blob/main/LICENSE). Model weights also follow the license of their Qwen3.5 and Qwen4 base models.
