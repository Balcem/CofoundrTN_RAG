"""Scripted fake chat model used to test the LangGraph wiring without network access."""
from __future__ import annotations

from langchain_core.messages import AIMessage, ToolMessage


class FakeLLM:
    """bind_tools -> calls the first relevant tool once, then answers using numbers from the tool output."""

    def __init__(self, plan=None):
        self.plan = plan
        self.tools: list[str] = []

    def bind_tools(self, tools, tool_choice=None):
        f = FakeLLM(self.plan)
        f.tools = [] if tool_choice == "none" else [t.name for t in tools]
        return f

    def with_structured_output(self, schema, **_kwargs):
        plan = self.plan

        class _S:
            def invoke(self, *_a, **_k):
                return schema(**plan)
        return _S()

    def invoke(self, messages, config=None):
        last = messages[-1]
        if self.tools and not isinstance(last, ToolMessage):
            name = "calculate_cash_runway" if "calculate_cash_runway" in self.tools else "search_documents"
            args = {"window_months": 3} if name == "calculate_cash_runway" else {"query": "délai de paiement", "collection": "internal"}
            return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": "call_1"}],
                             usage_metadata={"input_tokens": 100, "output_tokens": 10, "total_tokens": 110})
        if isinstance(last, ToolMessage):
            import json
            import re
            try:
                data = json.loads(last.content.split("...(truncated)")[0])
                n = data.get("runway_months")
            except Exception:  # noqa: BLE001
                n = None
            txt = f"Runway is {n} months." if n else "The payment term is 30 days [1]."
            return AIMessage(content=txt, usage_metadata={"input_tokens": 200, "output_tokens": 20, "total_tokens": 220})
        # synthesizer
        prompt = messages[-1].content
        import re
        m = re.search(r'"runway_months": ([\d.]+)', prompt)
        txt = (f"Le runway est de {m.group(1)} mois." if m else "Le délai de paiement est de 30 jours [1].")
        return AIMessage(content=txt, usage_metadata={"input_tokens": 500, "output_tokens": 40, "total_tokens": 540})
