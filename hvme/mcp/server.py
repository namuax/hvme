"""hvme-mcp: exposes the Hvme graph, validation, causal engine and orchestrator as MCP tools.

Run: hvme-mcp (or python -m hvme.mcp), stdio. Example Claude Desktop/Code config:
  {"mcpServers": {"hvme": {"command": "hvme-mcp", "env": {"HVME_HOME": "<work folder>", "HVME_LLM": "anthropic:claude-sonnet-5-5"}}}}
Tool names follow the hvme.graph.* / hvme.engine.* / hvme.validate.* namespaces, adapted to MCP naming rules (letters, digits, _).

File arguments (csv, docs, experiment_csv) must lie under an allowed folder: HVME_MCP_ROOTS (folders separated by os.pathsep) if set,
otherwise HVME_HOME and the server's working folder. A filesystem root is never an allowed folder. Tool arguments come from the
model, so this keeps a prompt-injected call from reading other files (their column names or text would reach the model or HVME_LLM).
"""
import json
import os
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from .. import __version__, api

mcp = FastMCP("hvme", instructions=(
    "Hvme causal toolkit. Build a causal graph (HCG) from a CSV and/or documents, validate it against data, then answer causal questions. "
    "Typical flow: graph_from_table → (graph_from_text → graph_merge) → validate_run → ask. "
    "Every causal number must come from these tools; report the evidence path, assumptions and graph sensitivity that `ask` returns."))
mcp._mcp_server.version = __version__  # FastMCP has no version argument; without this the server reports the mcp library version


def _roots() -> list[Path]:
    env = os.environ.get("HVME_MCP_ROOTS")
    if env:
        cand = [Path(p) for p in env.split(os.pathsep) if p]
    else:
        cand = [Path(os.environ["HVME_HOME"])] if os.environ.get("HVME_HOME") else []
        cand.append(Path.cwd())
    roots = [p.expanduser().resolve() for p in cand]
    return [r for r in roots if r != Path(r.anchor)]


def _file(path: str) -> str:
    """Return path if it lies under an allowed folder (see the module docstring); empty stays empty (optional argument)."""
    if not path:
        return path
    p = Path(path).expanduser().resolve()
    roots = _roots()
    if not any(p.is_relative_to(r) for r in roots):
        raise ValueError(f"{path!r} is outside the allowed folders {[str(r) for r in roots]}; set HVME_MCP_ROOTS to allow another folder")
    return str(p)


def _llm(spec: str) -> str | None:
    """LLM spec from a tool argument; a replay cache file is a file argument too."""
    if spec.startswith("replay:"):
        return "replay:" + _file(spec.removeprefix("replay:"))
    return spec or None


def _json(x) -> str:
    return json.dumps(x, ensure_ascii=False, default=str)


@mcp.tool()
def graph_from_table(csv: str, graph_id: str, domain: str = "", alpha: float = 0.01, mode: str = "hybrid", llm: str = "") -> str:
    """Build a causal graph from a CSV file (PC discovery + optional LLM pairwise priors + data validation). Saves it under graph_id."""
    return _json(api.graph_from_table(_file(csv), graph_id, domain, alpha, mode, _llm(llm)))


@mcp.tool()
def graph_from_text(docs: str, graph_id: str, domain: str = "", llm: str = "") -> str:
    """Build a causal graph from documents (JSONL with id/text, or a folder of .txt/.md). Needs an LLM (llm spec or HVME_LLM)."""
    return _json(api.graph_from_text(_file(docs), graph_id, domain, _llm(llm)))


@mcp.tool()
def graph_merge(text_graph: str, table_graph: str, graph_id: str, column_aliases: dict | None = None) -> str:
    """Merge a text-derived graph into a data-derived graph. column_aliases maps column → list of names used in the documents."""
    return _json(api.graph_merge(text_graph, table_graph, graph_id, column_aliases))


@mcp.tool()
def graph_get(graph_id: str) -> str:
    """Return the nodes and edges (status, confidence, evidence kinds) of a saved graph."""
    return _json(api.graph_get(graph_id))


@mcp.tool()
def graph_list() -> str:
    """List saved graph ids."""
    return _json(api.graph_list())


@mcp.tool()
def validate_run(graph_id: str, csv: str, n_perm: int = 100) -> str:
    """Validate a graph against data (L1 structure, L2 conditional-independence falsification). Updates edge statuses."""
    return _json(api.validate_run(graph_id, _file(csv), n_perm))


@mcp.tool()
def engine_identify(graph_id: str, treatment: str, outcome: str, csv: str = "") -> str:
    """Identify the causal effect of treatment on outcome (backdoor, frontdoor, IV). Columns missing from csv are treated as latent."""
    return _json(api.engine_identify(graph_id, treatment, outcome, _file(csv) or None))


@mcp.tool()
def engine_estimate(graph_id: str, csv: str, treatment: str, outcome: str, n_boot: int = 200) -> str:
    """Estimate the identified average causal effect with a bootstrap 95% interval."""
    return _json(api.engine_estimate(graph_id, _file(csv), treatment, outcome, n_boot))


@mcp.tool()
def engine_refute(graph_id: str, csv: str, treatment: str, outcome: str) -> str:
    """Run refutation tests (placebo treatment, random common cause, data subset) on the estimate."""
    return _json(api.engine_refute(graph_id, _file(csv), treatment, outcome))


@mcp.tool()
def engine_counterfactual(graph_id: str, csv: str, treatment: str, outcome: str, query: str = "ett", mediators: list[str] | None = None) -> str:
    """Counterfactual quantity from a binary SCM fitted to the data: ate, ett, nde, nie, pn, ps."""
    return _json(api.engine_counterfactual(graph_id, _file(csv), treatment, outcome, query, mediators))


@mcp.tool()
def ask(question: str, graph_id: str, csv: str, experiment_csv: str = "", experiment_treatment: str = "", llm: str = "") -> str:
    """Answer a causal question end to end: parse → validate → identify → estimate → refute → graph sensitivity → explanation (markdown)."""
    return _json(api.ask(question, graph_id, _file(csv), _file(experiment_csv) or None, experiment_treatment or None, _llm(llm)))


@mcp.tool()
def fast_noul(proposition: str, context: str = "") -> str:
    """Hvme-Fast single-pass yes/no judgement. If escalate is true, do not use p_yes; route to ask or lm_verify instead."""
    return _json(api.fast_noul(proposition, context))


@mcp.tool()
def fast_choice(question: str, options: list[str], context: str = "") -> str:
    """Hvme-Fast single-pass multiple choice. If escalate is true, the answer is low-confidence and must be escalated."""
    return _json(api.fast_choice(question, options, context))


@mcp.tool()
def fast_score(question: str, levels: int = 5, context: str = "") -> str:
    """Hvme-Fast single-pass ordinal score (1..levels) with its distribution. Escalate when escalate is true."""
    return _json(api.fast_score(question, levels, context))


@mcp.tool()
def classify_question(question: str, graph_id: str = "") -> str:
    """Classify a causal question by rung (1 association, 2 intervention, 3 counterfactual) with Hvme-Fast, escalating to Hvme-LM
    when unsure. With graph_id, also map treatment/outcome/mediators onto graph variables."""
    return _json(api.classify_question(question, graph_id))


@mcp.tool()
def lm_verify(graph_id: str, csv: str, treatment: str, outcome: str) -> str:
    """Hvme-LM (tool mode) independently answers whether the treatment raises the outcome from the verbalized graph and fitted
    probabilities; agree compares it with the sign of the engine ATE (None when the engine CI contains 0)."""
    return _json({k: v for k, v in api.lm_verify(graph_id, _file(csv), treatment, outcome).items() if k != "trace"})


@mcp.tool()
def ask_v1(question: str, graph_id: str, csv: str, experiment_csv: str = "", experiment_treatment: str = "", verify: bool = True) -> str:
    """Like ask, plus orchestrator v1 steps: Hvme-Fast rung routing for the question kind and a Hvme-LM independent check."""
    return _json(api.ask_v1(question, graph_id, _file(csv), _file(experiment_csv) or None, experiment_treatment or None, verify=verify))


def main() -> None:
    mcp.run()
