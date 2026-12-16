# Using hvme from an MCP client

Install the MCP extra and register the server with your client. With Claude Code:

```bash
pip install "hvme[mcp]"
claude mcp add hvme -e HVME_HOME=$PWD/hvme_work -- hvme-mcp
```

Any client that reads a JSON server list works the same way:

```json
{
  "mcpServers": {
    "hvme": {
      "command": "hvme-mcp",
      "env": {"HVME_HOME": "/path/to/hvme_work", "HVME_LLM": "hf:Qwen/Qwen3.5-9B@cuda:0"}
    }
  }
}
```

`HVME_LLM` is only needed for tools that read documents or analyse free-form questions with an LLM. The graph, validation and engine tools run without it.

File arguments (`csv`, `docs`, `experiment_csv`, a `replay:` cache) must be under an allowed folder: `HVME_HOME` and the folder the server was started in, or the folders listed in `HVME_MCP_ROOTS` (separated by `:` on Linux and macOS, `;` on Windows) when it is set. Tool arguments are written by the model, so a prompt-injected call cannot make the server read other files. To use data elsewhere, add its folder:

```bash
claude mcp add hvme -e HVME_HOME=$PWD/hvme_work -e HVME_MCP_ROOTS=$PWD/hvme_work:/data/shared -- hvme-mcp
```

Typical order of tool calls (the skills in `skills/` describe it in detail):

1. `graph_from_table` and/or `graph_from_text`, then `graph_merge`
2. `validate_run` — stop and report if the verdict is `fail`
3. `engine_identify` → `engine_estimate` → `engine_refute`
4. `engine_counterfactual` for ETT, NDE, NIE
5. or simply `ask` / `ask_v1`, which runs the whole chain and explains the answer
