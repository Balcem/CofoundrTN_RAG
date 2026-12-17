"""Retrieval evaluation (proposal §15.1): Recall@K, MRR and nDCG@10 for
dense, keyword (BM25), hybrid and hybrid + reranking, reported per collection.

Passage-level questions: a retrieved chunk is relevant if it belongs to the
expected document and contains the annotated answer span.
Document-level questions (regulatory corpus): a chunk is relevant if it belongs
to one of the expected documents. They are skipped if the regulatory PDFs were
not downloaded.

Usage:  python -m cofoundr.eval.retrieval_eval [--subset 0.3] [--gate]
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np

from cofoundr.config import get_settings
from cofoundr.rag.retriever import MODES, get_retriever

DATASET = Path(__file__).with_name("datasets") / "retrieval_questions.json"


def _norm(t: str) -> str:
    return re.sub(r"\s+", " ", t.replace("’", "'")).lower().strip()


def is_relevant(chunk: dict, q: dict) -> bool:
    if chunk["doc_id"] not in q["relevant_doc_ids"]:
        return False
    if q["level"] == "passage" and q.get("answer_span"):
        return _norm(q["answer_span"]) in _norm(chunk["text"])
    return True


def load_questions(retriever) -> tuple[list[dict], list[dict]]:
    indexed = {c["doc_id"] for c in retriever.chunks}
    qs = json.loads(DATASET.read_text(encoding="utf-8"))
    usable, skipped = [], []
    for q in qs:
        (usable if any(d in indexed for d in q["relevant_doc_ids"]) else skipped).append(q)
    return usable, skipped


def evaluate(questions: list[dict], mode: str, k_values: list[int], retriever=None) -> dict:
    r = retriever or get_retriever()
    kmax = max(max(k_values), 10)
    hits = {k: [] for k in k_values}
    rr, ndcg, lat = [], [], []
    per_question = []
    for q in questions:
        t0 = time.perf_counter()
        res = r.search(q["question"], kmax, mode, {"collection": q["collection"]})
        lat.append(time.perf_counter() - t0)
        rel = [is_relevant(c, q) for c in res]
        first = next((i for i, x in enumerate(rel) if x), None)
        for k in k_values:
            hits[k].append(1.0 if first is not None and first < k else 0.0)
        rr.append(0.0 if first is None else 1.0 / (first + 1))
        dcg = sum(1 / math.log2(i + 2) for i, x in enumerate(rel[:10]) if x)
        n_rel = max(1, min(10, sum(1 for c in r.chunks if is_relevant(c, q))))
        idcg = sum(1 / math.log2(i + 2) for i in range(n_rel))
        ndcg.append(dcg / idcg)
        per_question.append({"id": q["id"], "rank": None if first is None else first + 1})
    out = {f"recall@{k}": round(float(np.mean(v)), 4) for k, v in hits.items()}
    out.update({"mrr": round(float(np.mean(rr)), 4), "ndcg@10": round(float(np.mean(ndcg)), 4),
                "latency_ms": round(float(np.mean(lat)) * 1000, 1), "n": len(questions), "per_question": per_question})
    return out


def run(subset: float = 1.0, log_mlflow: bool = True) -> dict:
    s = get_settings()
    r = get_retriever()
    questions, skipped = load_questions(r)
    if subset < 1.0:
        questions = questions[:: max(1, int(round(1 / subset)))]
    ks = s.get("evaluation", "k_values")
    results = {"embedder": r.meta.get("embedder"), "reranker": s.reranker_model or "disabled", "n_questions": len(questions),
               "skipped_questions": [q["id"] for q in skipped], "modes": {}}
    for mode in MODES:
        res = {"all": evaluate(questions, mode, ks, r)}
        for coll in ("internal", "regulatory"):
            sub = [q for q in questions if q["collection"] == coll]
            if sub:
                res[coll] = evaluate(sub, mode, ks, r)
        for v in res.values():
            v.pop("per_question", None) if mode != "hybrid_rerank" else None
        results["modes"][mode] = res
    if subset == 1.0:
        (s.results_dir / "retrieval_eval.json").write_text(json.dumps(results, indent=2))
    if log_mlflow:
        from cofoundr.monitoring.tracking import mlflow_setup

        mlflow = mlflow_setup("rag-evaluation")
        with mlflow.start_run(run_name=f"retrieval-{results['embedder']}"):
            mlflow.log_params({"embedder": results["embedder"], "reranker": results["reranker"], "n_questions": len(questions),
                               "chunk_size": s.get("rag", "chunk_size"), "top_k": s.get("rag", "top_k")})
            for mode, res in results["modes"].items():
                for key in ("recall@1", "recall@5", "recall@10", "mrr", "ndcg@10"):
                    if key in res["all"]:
                        mlflow.log_metric(f"{mode}.{key.replace('@', '_at_')}", res["all"][key])
    return results


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--subset", type=float, default=1.0, help="fraction of questions (CI uses a subset)")
    p.add_argument("--gate", action="store_true", help="exit 1 if Recall@5 (hybrid) is below the CI threshold")
    p.add_argument("--no-mlflow", action="store_true")
    a = p.parse_args()
    res = run(a.subset, not a.no_mlflow)
    print(f"Embedder: {res['embedder']} | questions: {res['n_questions']} | skipped (docs not downloaded): {len(res['skipped_questions'])}")
    print(f"{'mode':<15}{'R@1':>7}{'R@3':>7}{'R@5':>7}{'R@10':>7}{'MRR':>7}{'nDCG':>7}")
    for mode, r in res["modes"].items():
        a_ = r["all"]
        print(f"{mode:<15}{a_['recall@1']:>7.3f}{a_['recall@3']:>7.3f}{a_['recall@5']:>7.3f}{a_['recall@10']:>7.3f}{a_['mrr']:>7.3f}{a_['ndcg@10']:>7.3f}")
    if a.gate:
        thr = get_settings().get("evaluation", "ci_gate", "min_recall_at_5")
        val = res["modes"]["hybrid"]["all"]["recall@5"]
        if val < thr:
            print(f"CI GATE FAILED: hybrid Recall@5 = {val} < {thr}")
            sys.exit(1)
        print(f"CI gate passed: hybrid Recall@5 = {val} >= {thr}")


if __name__ == "__main__":
    main()
