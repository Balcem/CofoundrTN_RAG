"""LangGraph multi-agent copilot: Supervisor -> Analytics / Knowledge -> Synthesizer -> Verifier.
Also contains the single-agent ReAct baseline used for the ablation study."""
from __future__ import annotations

import json
import operator
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from cofoundr.agents.llm import LLMUnavailable, clean_text, estimate_tokens, get_llm, invoke, limit, load_prompt
from cofoundr.agents.tool_client import call_tool, langchain_tools
from cofoundr.agents.verification import compact, verify_answer
from cofoundr.config import get_settings
from cofoundr.ml.features import today
from cofoundr.observability import run_config
from cofoundr.rag.chunking import guess_language
from cofoundr.tools.business import monthly_table

ANALYTICS_TOOLS = ["get_business_metrics", "calculate_cash_runway", "predict_customer_churn", "generate_business_report"]
KNOWLEDGE_TOOLS = ["search_documents", "compare_documents"]


class AgentTask(BaseModel):
    agent: Literal["analytics", "knowledge"]
    task: str = Field(description="Precise sub-task for this agent")


class Plan(BaseModel):
    agents: list[AgentTask] = Field(default_factory=list, description="Agents to call, in order")
    reasoning: str = Field("", description="One sentence explaining the routing")


class CopilotState(TypedDict, total=False):
    question: str
    language: str
    plan: list[dict]
    findings: Annotated[list, operator.add]
    tool_results: Annotated[list, operator.add]
    trace: Annotated[list, operator.add]
    ai_messages: Annotated[list, operator.add]
    answer: str
    verification: dict
    attempts: int


def _ctx() -> dict:
    s = get_settings()
    return {"company_name": s.get("company", "name"), "today": today().isoformat(), "last_month": str(monthly_table().index[-1])}


def _schema_tokens(tools) -> int:
    from langchain_core.utils.function_calling import convert_to_openai_tool

    try:
        return estimate_tokens(json.dumps([convert_to_openai_tool(t) for t in tools], ensure_ascii=False))
    except Exception:  # noqa: BLE001
        return 150 * len(tools)


def fit_messages(messages: list, budget: int) -> list:
    """Shorten the oldest tool outputs until the prompt fits the token budget (free-tier TPM limits)."""
    for m in messages:
        over = estimate_tokens(messages) - budget
        if over <= 0:
            break
        if isinstance(m, ToolMessage) and len(m.content) > 400:
            keep = max(300, len(m.content) - over * 3 - 50)
            m.content = m.content[:keep] + "...(truncated)"
    return messages


def _tool_message(result: dict | None, error: str | None, tc_id: str) -> ToolMessage:
    if result is None:
        return ToolMessage(content=f"ERROR: {error}", tool_call_id=tc_id)
    content = compact(result, 2400, text_chars=int(limit("LLM_CHUNK_CHARS")), max_results=int(limit("LLM_TOP_K")))
    return ToolMessage(content=content, tool_call_id=tc_id)


def run_react(system: str, task: str, tool_names: list[str], agent: str) -> dict:
    """Small ReAct loop: the LLM calls tools until it can write its findings.
    At most LLM_MAX_TOOL_ITERATIONS LLM turns; the last turn may not call tools, so the loop always ends with text."""
    tools = langchain_tools(tool_names)
    base = get_llm()
    llm = base.bind_tools(tools)
    try:
        last_llm = base.bind_tools(tools, tool_choice="none")
    except TypeError:  # test doubles
        last_llm = llm
    budget = int(limit("LLM_MAX_INPUT_TOKENS")) - _schema_tokens(tools)
    max_turns = max(1, int(limit("LLM_MAX_TOOL_ITERATIONS")))
    messages = [SystemMessage(system), HumanMessage(task)]
    tool_results, trace, ais = [], [], []
    content = ""
    for turn in range(max_turns):
        final = turn == max_turns - 1
        if final and turn > 0:
            messages.append(HumanMessage("Tool budget reached: write your answer now from the tool results above."))
        ai: AIMessage = invoke(last_llm if final else llm, fit_messages(messages, budget), f"{agent} turn {turn + 1}")
        ais.append(ai)
        if not ai.tool_calls or final:
            content = clean_text(ai.content) or "(no answer from the model)"
            break
        messages.append(ai)
        for tc in ai.tool_calls:
            args = dict(tc.get("args") or {})
            if tc["name"] == "search_documents":  # fewer, shorter passages for the LLM context
                args["top_k"] = min(int(args.get("top_k") or 5), int(limit("LLM_TOP_K")))
            if tc["name"] not in tool_names:
                result, tr = None, {"tool": tc["name"], "args": args, "ok": False, "error": "tool not allowed for this agent", "latency_ms": 0}
            else:
                result, tr = call_tool(tc["name"], args)
            tr["agent"] = agent
            trace.append(tr)
            if result is not None:
                tool_results.append({"tool": tc["name"], "args": tr["args"], "result": result, "agent": agent})
            messages.append(_tool_message(result, tr.get("error"), tc["id"]))
    return {"finding": content, "tool_results": tool_results, "trace": trace, "ai_messages": ais}


def collect_sources(tool_results: list[dict]) -> list[dict]:
    seen, sources = set(), []
    for tr in tool_results:
        if tr["tool"] == "search_documents":
            for r in tr["result"]["results"]:
                if r["chunk_id"] not in seen:
                    seen.add(r["chunk_id"])
                    sources.append(r)
    return sources


# --------------------------------------------------------------------- nodes
def supervisor(state: CopilotState) -> dict:
    ctx = _ctx()
    try:
        planner = get_llm().with_structured_output(Plan, method="function_calling")
        plan: Plan = invoke(planner, [SystemMessage(load_prompt("supervisor").format(**ctx)), HumanMessage(state["question"])], "supervisor")
        steps = [t.model_dump() for t in plan.agents]
        reasoning = plan.reasoning
    except LLMUnavailable:
        raise
    except Exception as exc:  # noqa: BLE001 — fall back to the deterministic router
        from cofoundr.agents.offline import route

        steps = [{"agent": a, "task": state["question"]} for a in route(state["question"])["agents"]]
        reasoning = f"fallback router ({type(exc).__name__})"
    return {"plan": steps, "language": guess_language(state["question"]),
            "trace": [{"agent": "supervisor", "tool": None, "plan": steps, "reasoning": reasoning, "ok": True}]}


def _agent_node(agent: str, tools: list[str]):
    def node(state: CopilotState) -> dict:
        task = next((p["task"] for p in state.get("plan", []) if p["agent"] == agent), state["question"])
        out = run_react(load_prompt(agent).format(**_ctx()), f"User question: {state['question']}\nYour sub-task: {task}", tools, agent)
        return {"findings": [{"agent": agent, "text": out["finding"]}], "tool_results": out["tool_results"], "trace": out["trace"],
                "ai_messages": out["ai_messages"]}
    return node


def synthesis_prompt(state: CopilotState) -> str:
    """Synthesizer prompt, shortened step by step until it fits LLM_MAX_INPUT_TOKENS."""
    sources = collect_sources(state.get("tool_results", []))[: int(limit("LLM_TOP_K")) + 2]
    feedback = ""
    v = state.get("verification")
    if v and not v["verified"]:
        feedback = (f"\nIMPORTANT — your previous answer contained unsupported numbers {v['unsupported_numbers'][:8]} "
                    f"or invalid citations {v['invalid_citations'][:8]}. Use only numbers present in the tool results.\n")
    budget = int(limit("LLM_MAX_INPUT_TOKENS"))
    chars, tr_limit, f_limit = int(limit("LLM_CHUNK_CHARS")), 1800, 1200
    while True:
        prompt = load_prompt("synthesizer").format(
            company_name=get_settings().get("company", "name"), language="French" if state.get("language") == "fr" else "English",
            feedback=feedback, question=state["question"],
            findings="\n\n".join(f"[{f['agent']}] {f['text'][:f_limit]}" for f in state.get("findings", [])) or "(no agent was needed)",
            tool_results="\n".join(f"- {t['tool']}({t['args']}): {compact(t['result'], tr_limit)}" for t in state.get("tool_results", [])
                                   if t["tool"] != "search_documents") or "(none)",
            sources="\n".join(f"[{i}] {s['title']}, p. {s['page']} ({s['collection']}): {s['text'][:chars]}" for i, s in enumerate(sources, start=1)) or "(none)",
        )
        if estimate_tokens(prompt) <= budget or chars <= 120:
            return prompt
        chars, tr_limit, f_limit = int(chars * 0.75), int(tr_limit * 0.75), int(f_limit * 0.75)


def synthesize(state: CopilotState) -> dict:
    ai = invoke(get_llm(), [HumanMessage(synthesis_prompt(state))], f"synthesizer (attempt {state.get('attempts', 0) + 1})")
    return {"answer": clean_text(ai.content), "ai_messages": [ai], "attempts": state.get("attempts", 0) + 1,
            "trace": [{"agent": "synthesizer", "tool": None, "ok": True}]}


def verify(state: CopilotState) -> dict:
    sources = collect_sources(state.get("tool_results", []))
    v = verify_answer(state["answer"], [t["result"] for t in state.get("tool_results", [])], sources, state["question"])
    return {"verification": v, "trace": [{"agent": "verifier", "tool": None, "ok": v["verified"], "details": v}]}


def _after_supervisor(state: CopilotState) -> str:
    agents = [p["agent"] for p in state.get("plan", [])]
    return "analytics" if "analytics" in agents else ("knowledge" if "knowledge" in agents else "synthesize")


def _after_analytics(state: CopilotState) -> str:
    return "knowledge" if "knowledge" in [p["agent"] for p in state.get("plan", [])] else "synthesize"


def _after_verify(state: CopilotState) -> str:
    return END if state["verification"]["verified"] or state.get("attempts", 0) >= limit("COPILOT_MAX_SYNTH_ATTEMPTS") else "synthesize"


def build_graph():
    g = StateGraph(CopilotState)
    g.add_node("supervisor", supervisor)
    g.add_node("analytics", _agent_node("analytics", ANALYTICS_TOOLS))
    g.add_node("knowledge", _agent_node("knowledge", KNOWLEDGE_TOOLS))
    g.add_node("synthesize", synthesize)
    g.add_node("verify", verify)
    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", _after_supervisor, ["analytics", "knowledge", "synthesize"])
    g.add_conditional_edges("analytics", _after_analytics, ["knowledge", "synthesize"])
    g.add_edge("knowledge", "synthesize")
    g.add_edge("synthesize", "verify")
    g.add_conditional_edges("verify", _after_verify, ["synthesize", END])
    return g.compile()


def run_multi_agent(question: str) -> dict:
    state = build_graph().invoke({"question": question, "attempts": 0}, config={"recursion_limit": 30, **run_config("copilot-multi-agent-graph", mode="multi")})
    return {"answer": state["answer"], "plan": state.get("plan", []), "tool_results": state.get("tool_results", []),
            "trace": state.get("trace", []), "ai_messages": state.get("ai_messages", []), "verification": state["verification"]}


def run_single_agent(question: str) -> dict:
    """Ablation baseline: one ReAct agent with every tool and no supervisor/synthesizer."""
    out = run_react(load_prompt("single_agent").format(**_ctx()), question, ANALYTICS_TOOLS + KNOWLEDGE_TOOLS, "single_agent")
    sources = collect_sources(out["tool_results"])
    v = verify_answer(out["finding"], [t["result"] for t in out["tool_results"]], sources, question)
    return {"answer": out["finding"], "plan": [], "tool_results": out["tool_results"], "trace": out["trace"] +
            [{"agent": "verifier", "tool": None, "ok": v["verified"], "details": v}], "ai_messages": out["ai_messages"], "verification": v}
