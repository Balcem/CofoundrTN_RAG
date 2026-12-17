"""LangSmith integration: tracing off by default, evaluation dataset and evaluators (no network)."""
from __future__ import annotations

import json

from cofoundr.config import get_settings
from cofoundr.eval import langsmith_eval as le


def test_tracing_is_off_by_default():
    import os

    s = get_settings()
    assert not s.langsmith_enabled
    assert os.environ.get("LANGSMITH_TRACING") == "false"


def test_shipped_corpus_is_indexed(environment):
    from cofoundr.rag.index import load_manifests
    from cofoundr.rag.retriever import get_retriever

    internal = [r for r in load_manifests() if r["collection"] == "internal"]
    assert len(internal) == 10
    assert {r["doc_id"] for r in internal} <= {c["doc_id"] for c in get_retriever().chunks}


def test_dataset_is_consistent():
    from cofoundr.data.download import MANIFEST
    from cofoundr.data.internal_docs import DOCS

    known = {d["doc_id"] for d in DOCS} | {line.split(",")[0] for line in MANIFEST.read_text(encoding="utf-8").splitlines()[1:]}
    rows = le.load_dataset()
    assert len({r["id"] for r in rows}) == len(rows) >= 20
    for r in rows:
        assert r["question"] and r["reference_answer"] and r["key_facts"]
        assert set(r["relevant_doc_ids"]) <= known, r["id"]


def test_deterministic_evaluators():
    ref = {"relevant_doc_ids": ["a"], "key_facts": ["30 jours", "J+45"], "reference_answer": "..."}
    out = {"answer": "Le délai est de 30 jours [1].", "retrieved_doc_ids": ["b", "a"], "contexts": []}
    assert le.retrieval_hit({}, out, ref)["score"] == 1.0
    assert le.retrieval_mrr({}, out, ref)["score"] == 0.5
    assert le.key_facts({}, out, ref)["score"] == 0.5


def test_llm_judges_parse_json(monkeypatch):
    monkeypatch.setattr(le, "_judge", lambda prompt: {"score": 1, "useful_passages": 2, "reason": "ok"})
    out = {"answer": "x", "retrieved_doc_ids": [], "contexts": ["p1", "p2", "p3", "p4"]}
    ref = {"reference_answer": "x", "relevant_doc_ids": [], "key_facts": []}
    assert le.answer_correctness({"question": "q"}, out, ref)["score"] == 1.0
    assert le.retrieval_relevance({"question": "q"}, out, ref)["score"] == 0.5
    assert le.groundedness({"question": "q"}, out, ref)["score"] == 1.0


def test_local_evaluation_runs_offline(environment):
    r = le.run_local("rag", with_llm=False)
    assert r["n"] >= 14
    assert r["summary"]["retrieval_hit"] >= 0.8
    saved = json.loads((get_settings().results_dir / "langsmith_eval_local.json").read_text(encoding="utf-8"))
    assert saved["summary"] == r["summary"]
