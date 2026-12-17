"""LangSmith evaluation of the RAG (dataset + experiment in LangSmith cloud).

1. Uploads (or syncs) the dataset `cofoundrtn-rag-qa` from datasets/rag_qa.json: 24 questions on the
   corpus (14 on the NexaFlow internal documents, 10 on the Tunisian regulatory texts), each with a
   reference answer, the documents that contain it and key facts.
2. Runs the RAG on every question (hybrid retrieval + LLM answer, or the full multi-agent copilot).
3. Scores each run with the evaluators below; LangSmith stores the experiment, so experiments
   (embedders, prompts, LLMs, rerankers) can be compared side by side in the UI.

Evaluators
* retrieval_hit         1 if one of the expected documents is in the top-k retrieved chunks
* retrieval_mrr         1 / rank of the first chunk from an expected document
* key_facts             share of the reference key facts found in the answer (no LLM needed)
* retrieval_relevance   LLM-as-judge: share of retrieved passages useful for the question     (needs an LLM)
* answer_correctness    LLM-as-judge: answer vs reference answer, 0 / 0.5 / 1                  (needs an LLM)
* groundedness          LLM-as-judge: is every claim of the answer supported by the passages  (needs an LLM)

The judges use the LLM of .env (LLM_API_KEY / LLM_BASE_URL / LLM_MODEL). Without an LLM, the answer is
extractive (best retrieved sentence) and only the first three evaluators run.

Questions whose documents are not indexed (regulatory PDFs not downloaded) are skipped.

Usage (from backend/):
    python -m cofoundr.eval.langsmith_eval                  # upload dataset + run experiment in LangSmith
    python -m cofoundr.eval.langsmith_eval --local          # same evaluation, printed only (no LangSmith key needed)
    python -m cofoundr.eval.langsmith_eval --target copilot # evaluate the whole multi-agent copilot instead of the RAG chain
    python -m cofoundr.eval.langsmith_eval --upload-only    # only create / update the dataset
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import unicodedata
from pathlib import Path

from cofoundr.config import get_settings
from cofoundr.observability import flush, traceable

DATASET_FILE = Path(__file__).with_name("datasets") / "rag_qa.json"
DATASET_NAME = "cofoundrtn-rag-qa"

ANSWER_PROMPT = """You answer questions about NexaFlow Tunisia and Tunisian startup regulation using ONLY the numbered passages.
Answer in the language of the question, in 1-3 sentences, with the exact figures of the passages, and cite passages as [1], [2].
If the passages do not contain the answer, say so.

QUESTION: {question}

PASSAGES:
{context}"""

CORRECTNESS_PROMPT = """You grade an answer against a reference answer. Return ONLY a JSON object {{"score": 0|0.5|1, "reason": "..."}}.
1 = the answer states the facts of the reference (same figures, same meaning; extra correct detail is fine).
0.5 = partly correct or incomplete. 0 = wrong, contradicts the reference, or does not answer.

QUESTION: {question}
REFERENCE ANSWER: {reference}
ANSWER: {answer}"""

RELEVANCE_PROMPT = """For the QUESTION, count how many of the {n} numbered PASSAGES contain information useful to answer it.
Return ONLY a JSON object {{"useful_passages": <int>, "reason": "..."}}.

QUESTION: {question}

PASSAGES:
{context}"""

GROUNDED_PROMPT = """Is every factual claim of the ANSWER supported by the PASSAGES? Return ONLY a JSON object
{{"score": 0|0.5|1, "reason": "..."}} (1 = fully supported, 0.5 = partly, 0 = unsupported or contradicted).

PASSAGES:
{context}

ANSWER: {answer}"""


# ----------------------------------------------------------------------------- helpers
def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower().replace("’", "'").replace("\u202f", " ").replace("\xa0", " "))
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"[\s,]+", " ", text).replace(" %", "%").strip()


def _context(docs: list[dict], limit: int = 900) -> str:
    return "\n".join(f"[{i}] ({d['doc_id']}, p.{d.get('page')}) {d['text'][:limit]}" for i, d in enumerate(docs, start=1))


def _judge(prompt: str) -> dict:
    from cofoundr.agents.llm import clean_text, get_llm, invoke

    raw = clean_text(invoke(get_llm(temperature=0), prompt, "langsmith eval").content)
    m = re.search(r"\{.*\}", raw if isinstance(raw, str) else str(raw), re.S)
    return json.loads(m.group(0)) if m else {}


def load_dataset() -> list[dict]:
    return json.loads(DATASET_FILE.read_text(encoding="utf-8"))


def indexed_doc_ids() -> set[str]:
    from cofoundr.rag.retriever import get_retriever

    return {c["doc_id"] for c in get_retriever().chunks}


# ----------------------------------------------------------------------------- targets
def _extractive(question: str, docs: list[dict]) -> str:
    """Offline answer: the retrieved sentence sharing most words with the question."""
    from cofoundr.rag.retriever import tokenize

    q = set(tokenize(question))
    best, score = "", -1
    for i, d in enumerate(docs[:3], start=1):
        for sent in re.split(r"(?<=[.;:])\s+", d["text"]):
            s = len(q & set(tokenize(sent)))
            if s > score:
                best, score = f"{sent.strip()} [{i}]", s
    return best or "No relevant passage found."


@traceable(name="rag-chain", run_type="chain")
def rag_chain(question: str, collection: str | None = None, k: int = 5, mode: str = "hybrid_rerank") -> dict:
    """Retrieval (hybrid + optional reranker) then generation with citations."""
    from cofoundr.rag.retriever import get_retriever

    docs = get_retriever().search(question, k=k, mode=mode, filters={"collection": collection} if collection else None)
    if get_settings().llm_enabled:
        from cofoundr.agents.llm import clean_text, get_llm, invoke

        answer = clean_text(invoke(get_llm(temperature=0), ANSWER_PROMPT.format(question=question, context=_context(docs)), "langsmith eval").content)
    else:
        answer = _extractive(question, docs)
    return {"answer": answer, "documents": docs}


def copilot_target(question: str) -> dict:
    from cofoundr.agents.service import run_copilot

    r = run_copilot(question)
    docs = [{"doc_id": s["doc_id"], "page": s["page"], "text": s["excerpt"], "title": s["title"]} for s in r["sources"]]
    return {"answer": r["answer"], "documents": docs}


def make_target(kind: str):
    def target(inputs: dict) -> dict:
        out = copilot_target(inputs["question"]) if kind == "copilot" else rag_chain(inputs["question"], inputs.get("collection"))
        return {"answer": out["answer"],
                "retrieved_doc_ids": [d["doc_id"] for d in out["documents"]],
                "contexts": [f"({d['doc_id']}, p.{d.get('page')}) {d['text']}" for d in out["documents"]]}
    return target


# ----------------------------------------------------------------------------- evaluators
# Signature used by LangSmith: (inputs, outputs, reference_outputs) -> {"key", "score", "comment"}
def retrieval_hit(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    hit = any(d in reference_outputs["relevant_doc_ids"] for d in outputs["retrieved_doc_ids"])
    return {"key": "retrieval_hit", "score": float(hit)}


def retrieval_mrr(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    rank = next((i for i, d in enumerate(outputs["retrieved_doc_ids"], start=1) if d in reference_outputs["relevant_doc_ids"]), None)
    return {"key": "retrieval_mrr", "score": 0.0 if rank is None else round(1 / rank, 4), "comment": f"first relevant rank: {rank}"}


def key_facts(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    facts = reference_outputs.get("key_facts") or []
    ans = _norm(outputs["answer"])
    found = [f for f in facts if _norm(f) in ans]
    return {"key": "key_facts", "score": round(len(found) / len(facts), 3) if facts else None,
            "comment": f"found {found} / {facts}"}


def answer_correctness(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    d = _judge(CORRECTNESS_PROMPT.format(question=inputs["question"], reference=reference_outputs["reference_answer"], answer=outputs["answer"]))
    return {"key": "answer_correctness", "score": float(d.get("score", 0)), "comment": d.get("reason", "")}


def retrieval_relevance(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    ctx = outputs["contexts"]
    if not ctx:
        return {"key": "retrieval_relevance", "score": 0.0, "comment": "no passage retrieved"}
    d = _judge(RELEVANCE_PROMPT.format(question=inputs["question"], n=len(ctx), context="\n".join(f"[{i}] {c[:900]}" for i, c in enumerate(ctx, 1))))
    useful = min(int(d.get("useful_passages", 0)), len(ctx))
    return {"key": "retrieval_relevance", "score": round(useful / len(ctx), 3), "comment": d.get("reason", "")}


def groundedness(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    ctx = "\n".join(f"[{i}] {c[:900]}" for i, c in enumerate(outputs["contexts"], 1)) or "(no passage)"
    d = _judge(GROUNDED_PROMPT.format(context=ctx, answer=outputs["answer"]))
    return {"key": "groundedness", "score": float(d.get("score", 0)), "comment": d.get("reason", "")}


def evaluators(with_llm: bool) -> list:
    base = [retrieval_hit, retrieval_mrr, key_facts]
    return base + [retrieval_relevance, answer_correctness, groundedness] if with_llm else base


# ----------------------------------------------------------------------------- LangSmith dataset
def _example_payload(q: dict) -> tuple[dict, dict, dict]:
    inputs = {"question": q["question"], "collection": q["collection"]}
    outputs = {"reference_answer": q["reference_answer"], "relevant_doc_ids": q["relevant_doc_ids"], "key_facts": q["key_facts"]}
    meta = {"qa_id": q["id"], "collection": q["collection"], "language": q["language"]}
    return inputs, outputs, meta


def sync_dataset(client, name: str = DATASET_NAME) -> str:
    """Creates the dataset, or brings it in line with rag_qa.json (examples matched by qa_id)."""
    rows = load_dataset()
    if client.has_dataset(dataset_name=name):
        ds = client.read_dataset(dataset_name=name)
    else:
        ds = client.create_dataset(name, description="CofoundrTN RAG Q&A over the NexaFlow internal documents and Tunisian "
                                                       "startup regulation (backend/cofoundr/eval/datasets/rag_qa.json)")
    existing = {(e.metadata or {}).get("qa_id"): e for e in client.list_examples(dataset_id=ds.id)}
    created = updated = 0
    for q in rows:
        inputs, outputs, meta = _example_payload(q)
        ex = existing.pop(q["id"], None)
        if ex is None:
            client.create_example(inputs=inputs, outputs=outputs, metadata=meta, dataset_id=ds.id)
            created += 1
        elif ex.inputs != inputs or ex.outputs != outputs:
            client.update_example(ex.id, inputs=inputs, outputs=outputs, metadata=meta)
            updated += 1
    for ex in existing.values():  # removed from the file
        client.delete_example(ex.id)
    print(f"Dataset '{name}': {len(rows)} examples ({created} created, {updated} updated, {len(existing)} deleted)")
    return str(ds.id)


# ----------------------------------------------------------------------------- run
def _experiment_metadata(target: str) -> dict:
    from cofoundr.rag.retriever import get_retriever

    s = get_settings()
    return {"target": target, "embedder": get_retriever().meta.get("embedder"), "reranker": s.reranker_model or "disabled",
            "llm": s.llm_model if s.llm_enabled else "none (extractive)", "prompt_version": s.prompt_version,
            "chunk_size": s.get("rag", "chunk_size"), "top_k": s.get("rag", "top_k")}


def run_local(target: str, with_llm: bool) -> dict:
    """The same evaluation without LangSmith (prints a table, writes results/langsmith_eval_local.json)."""
    indexed = indexed_doc_ids()
    rows = [q for q in load_dataset() if any(d in indexed for d in q["relevant_doc_ids"])]
    fn, evals = make_target(target), evaluators(with_llm)
    per, scores = [], {}
    for q in rows:
        inputs, ref, _ = _example_payload(q)
        out = fn(inputs)
        res = {e.__name__: e(inputs, out, ref)["score"] for e in evals}
        for k, v in res.items():
            if v is not None:
                scores.setdefault(k, []).append(v)
        per.append({"id": q["id"], **res, "answer": out["answer"][:200]})
        print(f"  {q['id']:<11} " + " ".join(f"{k}={v}" for k, v in res.items()))
    summary = {k: round(statistics.mean(v), 3) for k, v in scores.items()}
    result = {"n": len(rows), "skipped": len(load_dataset()) - len(rows), "metadata": _experiment_metadata(target), "summary": summary,
              "per_question": per}
    (get_settings().results_dir / "langsmith_eval_local.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def run_langsmith(target: str, with_llm: bool, prefix: str, concurrency: int) -> None:
    from langsmith import Client, evaluate

    client = Client(api_key=get_settings().langsmith_api_key)
    sync_dataset(client)
    indexed = indexed_doc_ids()
    examples = [e for e in client.list_examples(dataset_name=DATASET_NAME)
                if any(d in indexed for d in (e.outputs or {}).get("relevant_doc_ids", []))]
    skipped = sum(1 for _ in client.list_examples(dataset_name=DATASET_NAME)) - len(examples)
    if skipped:
        print(f"{skipped} examples skipped: their documents are not indexed (python manage.py download-docs, then ingest)")
    results = evaluate(make_target(target), data=examples, evaluators=evaluators(with_llm), experiment_prefix=prefix,
                       metadata=_experiment_metadata(target), max_concurrency=concurrency,
                       description=f"CofoundrTN {target} on {len(examples)} questions", client=client)
    flush()
    print(f"\nExperiment: {results.experiment_name}")
    print("Open https://smith.langchain.com -> Datasets & Experiments -> " + DATASET_NAME)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--target", choices=["rag", "copilot"], default="rag")
    p.add_argument("--local", action="store_true", help="evaluate locally, nothing sent to LangSmith")
    p.add_argument("--upload-only", action="store_true", help="only create / update the LangSmith dataset")
    p.add_argument("--no-llm-judge", action="store_true", help="only the deterministic evaluators")
    p.add_argument("--prefix", default=None, help="experiment name prefix (default: cofoundrtn-<target>)")
    p.add_argument("--concurrency", type=int, default=2)
    a = p.parse_args()
    s = get_settings()
    with_llm = s.llm_enabled and not a.no_llm_judge
    if not s.llm_enabled:
        print("No LLM configured: extractive answers, deterministic evaluators only (set LLM_API_KEY for the LLM-as-judge ones).")
    if a.local:
        r = run_local(a.target, with_llm)
        print(f"\n{r['n']} questions ({r['skipped']} skipped, documents not indexed)")
        print(json.dumps(r["summary"], indent=2))
        return
    if not s.langsmith_api_key:
        sys.exit("LANGSMITH_API_KEY is not set (see docs/LANGSMITH.md), or use --local")
    if a.upload_only:
        from langsmith import Client

        sync_dataset(Client(api_key=s.langsmith_api_key))
        return
    run_langsmith(a.target, with_llm, a.prefix or f"cofoundrtn-{a.target}", a.concurrency)


if __name__ == "__main__":
    main()
