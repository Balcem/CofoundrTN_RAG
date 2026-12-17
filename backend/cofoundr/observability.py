"""LangSmith tracing for the copilot (LangGraph agents) and the RAG retriever.

Off by default. Switch it on with three environment variables (in .env or the shell):

    LANGSMITH_API_KEY=lsv2_...        # https://smith.langchain.com -> Settings -> API Keys
    LANGSMITH_TRACING=true
    LANGSMITH_PROJECT=cofoundrtn      # project name shown in LangSmith (created on first trace)

What is traced, as one tree per question:
* `copilot` (chain): question -> answer, mode, engine, verification
  * LangGraph nodes (supervisor, analytics, knowledge, synthesize, verify) and every LLM call:
    traced automatically by LangChain / LangGraph once LANGSMITH_TRACING is on
  * `tool:<name>` (tool): every business / RAG tool call, local or through MCP
    * `rag.search` (retriever): query, filters and the retrieved chunks (shown as documents)

Without a key nothing is sent and the decorators below cost one environment lookup per call.
"""
from __future__ import annotations

import functools
import logging
from collections.abc import Callable
from typing import Any

from cofoundr.config import get_settings

log = logging.getLogger(__name__)


def enabled() -> bool:
    return get_settings().langsmith_enabled


def traceable(name: str | None = None, run_type: str = "chain", **kwargs: Any) -> Callable:
    """langsmith.traceable, or a no-op decorator if the package is missing."""
    try:
        from langsmith import traceable as _traceable
    except ImportError:  # pragma: no cover - langsmith ships with langchain-core
        return lambda fn: fn
    get_settings()  # makes sure LANGSMITH_* are normalised before the first call
    return _traceable(name=name, run_type=run_type, **kwargs)


def search_inputs(inputs: dict) -> dict:
    """Drops `self` from the traced inputs of HybridRetriever.search."""
    return {k: v for k, v in inputs.items() if k != "self"}


def retrieved_documents(outputs: Any) -> dict:
    """Retriever output in the shape LangSmith renders as documents."""
    results = outputs.get("output", outputs) if isinstance(outputs, dict) else outputs
    docs = []
    for r in results or []:
        meta = {k: v for k, v in r.items() if k != "text"}
        docs.append({"page_content": r.get("text", ""), "type": "Document", "metadata": meta})
    return {"documents": docs}


def tool_trace(fn: Callable) -> Callable:
    """Traces a call_tool(name, args) function as a LangSmith tool run named tool:<name>."""
    @functools.wraps(fn)
    def wrapper(name: str, args: dict):
        if not enabled():
            return fn(name, args)
        return traceable(name=f"tool:{name}", run_type="tool")(fn)(name, args)
    return wrapper


def run_config(name: str, **metadata: Any) -> dict:
    """LangChain RunnableConfig fields that name a LangGraph run and tag it in LangSmith."""
    s = get_settings()
    return {"run_name": name, "tags": ["cofoundrtn", f"prompt-{s.prompt_version}"],
            "metadata": {"llm_model": s.llm_model, "prompt_version": s.prompt_version, "embedder": s.embedding_backend, **metadata}}


def flush() -> None:
    """Sends the pending traces (call at the end of a CLI script; the API process flushes in the background)."""
    if not enabled():
        return
    try:
        from langchain_core.tracers.langchain import wait_for_all_tracers

        wait_for_all_tracers()
    except Exception:  # noqa: BLE001
        pass
    try:
        from langsmith.run_trees import get_cached_client

        get_cached_client().flush()
    except Exception as exc:  # noqa: BLE001
        log.debug("LangSmith flush failed: %s", exc)


def status() -> dict:
    s = get_settings()
    return {"enabled": s.langsmith_enabled, "project": s.langsmith_project if s.langsmith_enabled else None,
            "api_key_set": bool(s.langsmith_api_key), "tracing_flag": s.langsmith_tracing}
