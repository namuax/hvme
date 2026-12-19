# Changelog

## 0.1.6 (2026-12-19)

- New graphs record the hvme version that built them in `provenance.pipeline` (for example `hvme 0.1.6`). Since 0.1.0 every graph said `hvme 0.0.1`, a value left over from before the first release. Graph files written by earlier versions load unchanged and keep their old value.

## 0.1.5 (2026-12-16)

Security fixes from an SSDLC review (SAST, dependency and secret scans, threat model). No known vulnerabilities were found in the dependencies.

- Graph ids must be plain names: letters of any script (Korean ids such as `매출_2026` keep working), digits, `_`, `.`, `-`, not starting with `.` or `-`. Spaces and path separators are no longer accepted. A `graph_id` such as `../x` could read or write a `.hcg.json` file outside `data/graphs`; it now raises `ValueError`.
- The MCP server only reads files (`csv`, `docs`, `experiment_csv`, `replay:` caches) under `HVME_HOME` and its working folder, or under the folders in the new `HVME_MCP_ROOTS`. Before, a prompt-injected tool call could make it read any file the user can read and pass column names or text to the model or `HVME_LLM`. A filesystem root is never allowed. **If your MCP client passes data from other folders, set `HVME_MCP_ROOTS`.** The Python API is unchanged.
- GitHub Actions are pinned to commit SHAs (same versions as before) and Dependabot proposes updates, so a moved tag cannot change the release job, which holds the PyPI publishing token.

## 0.1.4 (2026-12-16)

- `hvme.providers.remote` imports `transformers` only when a tokenizer is loaded. In 0.1.3 the import was at module level, so on the base install (without the `vllm` or `hf` extra) `hvme.lm.sample` (`generate_tools`) and the Rung routing tool loop failed with `ModuleNotFoundError: transformers`, and the CI run failed.

## 0.1.3 (2026-12-16)

- Qwen4-based models work in the tool loop. Qwen4 registers `<tool_call>` / `</tool_call>` as special tokens: `RemoteProvider` now keeps them in vLLM output (`skip_special_tokens` off for such tokenizers) and `generate_tools` keeps them when decoding HF generations, so the `</tool_call>` stop is seen. The tool-result turn is built from the tokenizer's own chat template (`hvme.lm.sample.tool_turn`), since Qwen4 returns results in a separate `tool` role; for Qwen3.5 it is the same string as before.
- `hvme.providers.remote.load_tokenizer` uses the Jinja-only tokenizer in `tokenizer-compat/` when a local folder or Hugging Face repo has one (the top-level Qwen4 tokenizer needs `trust_remote_code`). `RemoteProvider`, `HFProvider` and `HVME_LM` go through it, so `HVME_LM=namuax/hvme-lm-35b` works.
- The engine reports an undefined PN/PS bound (denominator 0) as a tool error, and the tool loop turns a `ZeroDivisionError` into an error message for the model instead of stopping.
- README, `examples/05_serve_vllm.md` and `bench/lm_35b.json`: hvme LM 35B (`namuax/hvme-lm-35b`, Qwen4-35B-A3B, merged BF16). The other released models (`hvme-cot-122b-lora`, `hvme-cot-397b-lora`, `hvme-core-1.5b`) are listed in the README.

## 0.1.2 (2026-11-23)

- Model defaults are the published Hugging Face models: `HVME_FAST` = `namuax/hvme-fast-4b`, `HVME_ROUTER` = `namuax/hvme-router-4b`, `HVME_LM` = `namuax/hvme-lm-9b`. In 0.1.1 they pointed at local folders under `HVME_HOME`, so `fast_*`, `classify_question`, `lm_verify` and `ask_v1` failed with an `OSError` unless the variables were set, and Rung routing fell back to the Fast model.
- Engine functions check variable names against the graph and raise `ValueError` listing the graph's variables (was a bare `KeyError`); an unknown graph id lists the known graphs; `engine_counterfactual` rejects an unknown query.
- The MCP server reports the hvme version in `serverInfo` (was the mcp library version).

## 0.1.1 (2026-11-23)

- README and `bench/` numbers now come from the published models: LM 9B v2.19 (CaLM-lite 91.8, CauGym 75.7, CLadder 150 90.0, KoCLadder 0.787 as the mean of three runs, KoCorr2Cause 0.976) and Router 4B ko3 seed 1 (CLadder Rung 0.997, KoCLadder Rung 0.987). 0.1.0 showed numbers from an earlier checkpoint.
- `hvme.__version__` matches the package version (0.1.0 reported 0.0.1).
- GitHub Actions moved to Node 24 releases (checkout v5, setup-python v6, upload/download-artifact v7).

## 0.1.0 (2026-11-23)

- First PyPI release. Model weights are on Hugging Face: `namuax/hvme-lm-9b`, `hvme-lm-4b`, `hvme-fast-4b`, `hvme-router-4b`.
- `FastJudge.load` reads `hvme_fast.json` (calibrated temperatures) from a Hugging Face repo id as well as from a local folder.

- First public tree: causal graph schema (HCG), graph construction from tables and text, DAG validation, symbolic causal engine, Gym question generator, single-pass judge, LM tool trajectories and training code, orchestrator, MCP server (17 tools) and nine agent skills.
- Package renamed to `hvme` (import `hvme`, CLI `hvme-mcp`, environment variables `HVME_*`).
- All code comments, docstrings, notebooks and skills are in English. Korean remains only where it is functional (Korean prompts, question templates, answer text, test inputs) and in `README.ko.md`.
- Added `docs/` (architecture, HCG format, engine, LM tools, training, evaluation), `bench/` (result summaries behind the README numbers), more `examples/` and an architecture diagram.
- `causal_discovery` reads more Korean condition phrasings ("B 를 주었을 때", "하에서", "일 때", condition after the pair). With it, the 9B LM scores the same on Korean Corr2Cause as on English (0.976).
- Added `hvme.gym.kosurf` (Gym v3.10): renders English CLadder-style bare items directly into Korean from templates (graph, probability statements, rules, query), keeping the English labels and engine values, so no translation check is needed.
- Explanations label correlation-vs-causation questions as Rung 2 (`orchestrator.explain.RUNG["association"]`), the same rule CLadder uses for backdoor-adjustment questions. Routing is unchanged.
- The engine prints values below the printed precision as 0 (`+0.0000`). Fit residue such as -2.7e-12 used to print as `-0.0000`, and the LM read it as negative.
