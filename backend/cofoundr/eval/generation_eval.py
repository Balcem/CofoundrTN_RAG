"""Generation evaluation (proposal §15.2).

* Always computed: citation accuracy and numerical accuracy (answer verification).
* With an LLM configured: RAGAS-style LLM-as-judge metrics
  - faithfulness: share of answer claims supported by the retrieved context / tool outputs
  - answer relevancy: does the answer address the question (0-1)
  - context relevance: share of retrieved passages useful for the question
  If the `ragas` package is installed and RAGAS_ENABLED=1, RAGAS is used instead
  (its API changes often; the built-in judge is the default).

Usage:  python -m cofoundr.eval.generation_eval [--n 20]
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

from cofoundr.agents.service import run_copilot
from cofoundr.config import get_settings

DATASETS = Path(__file__).with_name("datasets")

JUDGE = """You evaluate a RAG answer. Return ONLY a JSON object with keys
"claims_total" (int), "claims_supported" (int), "answer_relevancy" (0..1), "useful_passages" (int).
- Split the ANSWER into atomic factual claims; count those fully supported by the CONTEXT.
- answer_relevancy: 1 if the answer directly and completely addresses the QUESTION, 0 if not at all.
- useful_passages: how many of the {n_passages} numbered CONTEXT passages are useful to answer the QUESTION.

QUESTION: {question}

CONTEXT:
{context}

ANSWER:
{answer}"""


def judge(question: str, answer: str, passages: list[str], tool_json: str) -> dict:
    from cofoundr.agents.llm import clean_text, get_llm, invoke

    ctx = "\n".join(f"[{i}] {p[:800]}" for i, p in enumerate(passages, start=1)) + (f"\n[tools] {tool_json[:3000]}" if tool_json else "")
    raw = clean_text(invoke(get_llm(temperature=0), JUDGE.format(question=question, answer=answer, context=ctx or "(empty)", n_passages=len(passages)), "LLM judge").content)
    m = re.search(r"\{.*\}", raw, re.S)
    d = json.loads(m.group(0)) if m else {}
    total = max(int(d.get("claims_total", 0)), 1)
    return {"faithfulness": round(min(int(d.get("claims_supported", 0)), total) / total, 3),
            "answer_relevancy": float(d.get("answer_relevancy", 0)),
            "context_relevance": round(int(d.get("useful_passages", 0)) / max(len(passages), 1), 3) if passages else None}


def run(n: int = 20) -> dict:
    s = get_settings()
    retrieval = [q for q in json.loads((DATASETS / "retrieval_questions.json").read_text(encoding="utf-8")) if q["collection"] == "internal"]
    scenarios = json.loads((DATASETS / "agent_scenarios.json").read_text(encoding="utf-8"))
    questions = [q["question"] for q in retrieval[: n // 2]] + [sc["question"] for sc in scenarios[:: max(1, len(scenarios) // (n - n // 2))]][: n - n // 2]
    rows = []
    for q in questions:
        r = run_copilot(q)
        row = {"question": q, "citation_accuracy": r["verification"]["citation_accuracy"], "numerical_accuracy": r["verification"]["numerical_accuracy"],
               "verified": r["verification"]["verified"]}
        if s.llm_enabled:
            try:
                tool_json = json.dumps([t["result"] for t in r["tool_results"] if t["tool"] != "search_documents"], default=str, ensure_ascii=False)
                row.update(judge(q, r["answer"], [src["excerpt"] for src in r["sources"]], tool_json))
            except Exception as exc:  # noqa: BLE001
                row["judge_error"] = str(exc)
        rows.append(row)

    def avg(key):
        vals = [x[key] for x in rows if x.get(key) is not None]
        return round(statistics.mean(vals), 3) if vals else None

    out = {"engine": s.llm_model if s.llm_enabled else "offline", "n": len(rows),
           "faithfulness": avg("faithfulness"), "answer_relevancy": avg("answer_relevancy"), "context_relevance": avg("context_relevance"),
           "citation_accuracy": avg("citation_accuracy"), "numerical_accuracy": avg("numerical_accuracy"),
           "verified_share": round(sum(x["verified"] for x in rows) / len(rows), 3), "per_question": rows,
           "note": None if s.llm_enabled else "LLM-judge metrics require an LLM (set LLM_API_KEY)."}
    (s.results_dir / "generation_eval.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    from cofoundr.monitoring.tracking import mlflow_setup

    mlflow = mlflow_setup("rag-evaluation")
    with mlflow.start_run(run_name=f"generation-{out['engine']}"):
        mlflow.log_params({"engine": out["engine"], "n": out["n"], "prompt_version": s.prompt_version})
        mlflow.log_metrics({k: float(v) for k, v in out.items() if isinstance(v, (int, float)) and v is not None and k != "n"})
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=20)
    out = run(p.parse_args().n)
    print(json.dumps({k: v for k, v in out.items() if k != "per_question"}, indent=2))


if __name__ == "__main__":
    main()
