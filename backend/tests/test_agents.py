from cofoundr.agents.offline import route
from cofoundr.agents.service import run_copilot


def test_offline_router():
    assert route("Quel est notre runway ?")["agents"] == ["analytics"]
    assert route("Quelle est la durée de validité du label startup ?")["agents"] == ["knowledge"]
    both = route("Our revenue increased but our cash position is getting worse. Why?")
    assert set(both["agents"]) == {"analytics", "knowledge"}


def test_offline_copilot_answer_is_verified():
    r = run_copilot("What is our current cash runway?", offline=True)
    assert r["verification"]["verified"]
    assert "calculate_cash_runway" in r["tools_called"]


def test_langgraph_wiring_with_fake_llm(monkeypatch):
    from fake_llm import FakeLLM

    import cofoundr.agents.graph as g
    from cofoundr.config import get_settings

    fake = FakeLLM(plan={"agents": [{"agent": "analytics", "task": "runway"}, {"agent": "knowledge", "task": "terms"}], "reasoning": "test"})
    monkeypatch.setattr(g, "get_llm", lambda *a, **k: fake)
    monkeypatch.setattr(get_settings(), "llm_api_key", "fake")
    multi = run_copilot("Runway and payment terms?", mode="multi")
    assert multi["agents"] == ["analytics", "knowledge"]
    assert multi["verification"]["verified"]
    single = run_copilot("Runway?", mode="single")
    assert single["agents"] == ["single_agent"]


# ------------------------------------------------- free-tier guard rails (Groq 8K TPM, 429/413, timeouts)
def _api_error(cls, status: int, headers: dict | None = None, message: str = "limit"):
    import httpx

    req = httpx.Request("POST", "https://api.example.test/v1/chat/completions")
    return cls(message, response=httpx.Response(status, headers=headers or {}, request=req), body=None)


def test_invoke_waits_on_short_429_then_succeeds(monkeypatch):
    import openai

    from cofoundr.agents import llm

    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    calls = []

    class R:
        def invoke(self, messages, config=None):
            calls.append(1)
            if len(calls) == 1:
                raise _api_error(openai.RateLimitError, 429, {"retry-after": "2"})
            return "ok"

    assert llm.invoke(R(), ["hi"], "test") == "ok" and len(calls) == 2


def test_invoke_gives_clear_errors_for_413_daily_quota_and_long_waits(monkeypatch):
    import openai
    import pytest

    from cofoundr.agents import llm

    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    cases = [_api_error(openai.APIStatusError, 413, message="Request too large ... TPM Limit 8000, Requested 9123"),
             _api_error(openai.RateLimitError, 429, {"retry-after": "3"}, "Rate limit reached ... tokens per day (TPD)"),
             _api_error(openai.RateLimitError, 429, {"retry-after": "600"})]
    for err in cases:
        class R:
            def invoke(self, messages, config=None, _e=err):
                raise _e
        with pytest.raises(llm.LLMUnavailable):
            llm.invoke(R(), ["hi"], "test")
    assert llm._duration("1m3.5s") == 63.5 and llm._duration("250ms") == 0.25


def test_react_loop_is_capped_and_prompts_stay_small(monkeypatch):
    from langchain_core.messages import AIMessage

    import cofoundr.agents.graph as g
    from cofoundr.agents.llm import estimate_tokens, limit

    sizes = []

    class Greedy:  # always asks for more searches, as a looping model would
        def __init__(self, tools=True):
            self.tools = tools

        def bind_tools(self, tools, tool_choice=None):
            return Greedy(tool_choice != "none")

        def invoke(self, messages, config=None):
            sizes.append(estimate_tokens(messages))
            if not self.tools:
                return AIMessage(content="<think>hidden</think>Final answer.")
            return AIMessage(content="", tool_calls=[{"name": "search_documents", "args": {"query": f"q{i}", "top_k": 20}, "id": f"c{len(sizes)}{i}"}
                                                     for i in range(4)])

    monkeypatch.setattr(g, "get_llm", lambda *a, **k: Greedy())
    out = g.run_react("system", "task", g.KNOWLEDGE_TOOLS, "knowledge")
    assert len(sizes) == int(limit("LLM_MAX_TOOL_ITERATIONS"))
    assert max(sizes) <= limit("LLM_MAX_INPUT_TOKENS")
    assert out["finding"] == "Final answer."
    assert all(t["args"]["top_k"] <= limit("LLM_TOP_K") for t in out["tool_results"])


def test_llm_unavailable_falls_back_to_offline_answer(monkeypatch):
    import cofoundr.agents.graph as g
    from cofoundr.agents.llm import LLMUnavailable
    from cofoundr.config import get_settings

    def boom(*a, **k):
        raise LLMUnavailable("LLM rate limit reached (daily quota)")

    monkeypatch.setattr(g, "get_llm", boom)
    monkeypatch.setattr(get_settings(), "llm_api_key", "fake")
    out = run_copilot("Quel est le délai de paiement de nos factures ?", mode="multi")
    assert out["mode"] == "offline" and "daily quota" in out["warning"]
    assert out["engine"].startswith("offline fallback") and out["sources"]
