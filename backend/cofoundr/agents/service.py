"""Entry point used by the API and the evaluation: runs the copilot (multi-agent,
single-agent baseline or offline mode) and records a trace for monitoring."""
from __future__ import annotations

import json
import logging
import time
import uuid
from datetime import datetime

from cofoundr.agents.llm import LLMUnavailable, reset_deadline, start_deadline, usage_cost
from cofoundr.agents.verification import verify_answer
from cofoundr.config import get_settings
from cofoundr.observability import traceable
from cofoundr.rag.chunking import guess_language


def _offline(question: str) -> dict:
    from cofoundr.agents.graph import collect_sources
    from cofoundr.agents.offline import compose, route
    from cofoundr.agents.tool_client import call_tool

    plan = route(question)
    tool_results, trace = [], [{"agent": "supervisor", "tool": None, "plan": [{"agent": a, "task": question} for a in plan["agents"]],
                                "reasoning": "keyword router (offline)", "ok": True}]
    for name, args in plan["calls"]:
        result, tr = call_tool(name, args)
        tr["agent"] = "knowledge" if name in ("search_documents", "compare_documents") else "analytics"
        trace.append(tr)
        if result is not None:
            tool_results.append({"tool": name, "args": tr["args"], "result": result, "agent": tr["agent"]})
    sources = collect_sources(tool_results)
    answer = compose(question, [(t["tool"], t["result"]) for t in tool_results], sources)
    v = verify_answer(answer, [t["result"] for t in tool_results], sources, question)
    trace.append({"agent": "verifier", "tool": None, "ok": v["verified"], "details": v})
    return {"answer": answer, "plan": [{"agent": a, "task": question} for a in plan["agents"]], "tool_results": tool_results,
            "trace": trace, "ai_messages": [], "verification": v}


@traceable(name="copilot", run_type="chain", tags=["cofoundrtn"])
def run_copilot(question: str, mode: str = "multi", offline: bool | None = None) -> dict:
    s = get_settings()
    use_offline = (not s.llm_enabled) if offline is None else offline
    warning = None
    start = time.perf_counter()
    if use_offline:
        out = _offline(question)
        engine = "offline"
    else:
        from cofoundr.agents.graph import run_multi_agent, run_single_agent

        token = start_deadline()
        try:
            out = run_multi_agent(question) if mode == "multi" else run_single_agent(question)
            engine = s.llm_model
        except LLMUnavailable as exc:
            # Free-tier limits (429/413/timeout): answer with the deterministic copilot instead of failing.
            logging.getLogger(__name__).warning("LLM unavailable, offline fallback: %s", exc)
            out = _offline(question)
            use_offline, warning = True, str(exc)
            engine = f"offline fallback ({s.llm_model})"
            note = (f"> *Le LLM n'a pas pu répondre à temps (limite du fournisseur : {exc}). Réponse produite par le mode hors ligne.*\n\n"
                    if guess_language(question) == "fr" else
                    f"> *The LLM could not answer in time (provider limit: {exc}), so this answer comes from the offline mode.*\n\n")
            out["answer"] = note + out["answer"]
        finally:
            reset_deadline(token)
    from cofoundr.agents.graph import collect_sources

    sources = collect_sources(out["tool_results"])
    agents = sorted({t.get("agent") for t in out["trace"] if t.get("agent") in ("analytics", "knowledge", "single_agent")})
    result = {
        "trace_id": uuid.uuid4().hex[:16], "question": question, "answer": out["answer"], "mode": "offline" if use_offline else mode,
        "engine": engine, "warning": warning, "prompt_version": s.prompt_version, "agents": agents, "plan": out["plan"],
        "tools_called": [t["tool"] for t in out["trace"] if t.get("tool")],
        "trace": out["trace"], "verification": out["verification"],
        "sources": [{k: src[k] for k in ("chunk_id", "doc_id", "title", "page", "collection", "language", "doc_type", "official_ref", "source_url")}
                    | {"index": i, "excerpt": src["text"][:400]} for i, src in enumerate(sources, start=1)],
        "tool_results": [{"tool": t["tool"], "args": t["args"], "result": t["result"]} for t in out["tool_results"]],
        "latency_s": round(time.perf_counter() - start, 2), "usage": usage_cost(out["ai_messages"]),
        "created_at": datetime.utcnow().isoformat(timespec="seconds"),
    }
    _log_trace(result)
    return result


def _log_trace(r: dict) -> None:
    path = get_settings().data_dir / "traces.jsonl"
    slim = {k: r[k] for k in ("trace_id", "created_at", "question", "mode", "engine", "prompt_version", "agents", "tools_called", "latency_s", "usage")}
    slim["verified"] = r["verification"]["verified"]
    slim["numerical_accuracy"] = r["verification"]["numerical_accuracy"]
    slim["tool_errors"] = sum(1 for t in r["trace"] if t.get("tool") and not t.get("ok"))
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(slim, ensure_ascii=False) + "\n")


def read_traces(limit: int = 500) -> list[dict]:
    path = get_settings().data_dir / "traces.jsonl"
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()[-limit:]
    return [json.loads(x) for x in lines if x.strip()]
