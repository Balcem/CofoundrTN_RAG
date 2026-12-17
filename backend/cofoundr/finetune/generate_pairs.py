"""Build fine-tuning data for retrieval models (proposal §13.1).

1. Synthetic query generation: an LLM writes 3 questions (FR/EN) per chunk.
   Without an LLM, a heuristic generator turns section headings and key sentences
   into questions (lower quality, but lets the pipeline run end to end).
2. Quality filtering: keep a pair only if the base retriever ranks the source chunk
   in the top 20 (round-trip consistency) and the question is not a copy of the passage.
3. Hard negatives: high BM25 / dense candidates that are not the source chunk.
4. Leakage control: split BY DOCUMENT; questions too similar to the manual
   evaluation set are removed (the manual set is never used for training).

Usage:  python -m cofoundr.finetune.generate_pairs [--collections regulatory internal]
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from cofoundr.config import get_settings
from cofoundr.rag.retriever import get_retriever, tokenize

GEN_PROMPT = """You create training data for a search engine about Tunisian startup regulation and company documents.
Write {n} different questions that a startup founder could ask and that are answered by the PASSAGE below.
Mix French and English (mostly French if the passage is in French). Do not copy sentences from the passage.
Return ONLY a JSON list of strings.

PASSAGE (from "{title}"):
{text}"""


def out_dir() -> Path:
    p = get_settings().data_dir / "finetune"
    p.mkdir(parents=True, exist_ok=True)
    return p


def llm_questions(chunk: dict, n: int) -> list[str]:
    from cofoundr.agents.llm import clean_text, get_llm, invoke

    raw = clean_text(invoke(get_llm(temperature=0.7), GEN_PROMPT.format(n=n, title=chunk["title"], text=chunk["text"][:1500]), "pair generation").content)
    m = re.search(r"\[.*\]", raw, re.S)
    return [q.strip() for q in json.loads(m.group(0)) if isinstance(q, str) and len(q) > 10][:n] if m else []


def heuristic_questions(chunk: dict, n: int) -> list[str]:
    fr = chunk.get("language") == "fr"
    text = re.sub(r"\s+", " ", chunk["text"])
    heads = re.findall(r"(?:Art(?:icle)?\.?\s*\d+|\d+\.\s+[A-ZÉÈ][^.:\n]{3,60})", chunk["text"])
    sentences = [x for x in re.split(r"(?<=[.;:])\s+", text) if 40 < len(x) < 300]
    qs = []
    for h in heads[:n]:
        h = re.sub(r"^\d+\.\s*", "", h).strip()
        qs.append(f"Que prévoit le document « {chunk['title']} » concernant {h.lower()} ?" if fr else f"What does {chunk['title']} say about {h.lower()}?")
    random.shuffle(sentences)
    for sent in sentences:
        if len(qs) >= n:
            break
        words = [w for w in tokenize(sent) if len(w) > 4][:6]
        if len(words) >= 3:
            qs.append(("Quelles sont les règles sur " if fr else "What are the rules about ") + " ".join(words) + " ?")
    return qs[:n]


def jaccard(a: str, b: str) -> float:
    x, y = set(tokenize(a)), set(tokenize(b))
    return len(x & y) / max(len(x | y), 1)


def run(collections: list[str], queries_per_chunk: int | None = None, seed: int = 42) -> dict:
    random.seed(seed)
    s = get_settings()
    n = queries_per_chunk or s.get("finetune", "queries_per_chunk")
    r = get_retriever()
    eval_qs = [q["question"] for q in json.loads((Path(__file__).parents[1] / "eval" / "datasets" / "retrieval_questions.json").read_text(encoding="utf-8"))]
    chunks = [c for c in r.chunks if c["collection"] in collections]
    if not chunks:
        raise SystemExit(f"No chunks in collections {collections}. Index documents first (make ingest / make download-docs).")
    pairs, stats = [], {"generated": 0, "kept": 0, "dropped_roundtrip": 0, "dropped_copy": 0, "dropped_eval_overlap": 0,
                        "generator": "llm" if s.llm_enabled else "heuristic"}
    for c in chunks:
        try:
            qs = llm_questions(c, n) if s.llm_enabled else heuristic_questions(c, n)
        except Exception:  # noqa: BLE001
            qs = heuristic_questions(c, n)
        for q in qs:
            stats["generated"] += 1
            if jaccard(q, c["text"]) > 0.5:
                stats["dropped_copy"] += 1
                continue
            if any(jaccard(q, e) > 0.6 for e in eval_qs):
                stats["dropped_eval_overlap"] += 1
                continue
            cands = r.search(q, 20, "hybrid", {})
            ids = [x["chunk_id"] for x in cands]
            if c["chunk_id"] not in ids:
                stats["dropped_roundtrip"] += 1
                continue
            negs = [x["text"] for x in cands if x["chunk_id"] != c["chunk_id"] and x["doc_id"] != c["doc_id"]][:3] or \
                   [x["text"] for x in cands if x["chunk_id"] != c["chunk_id"]][:3]
            if not negs:
                continue
            pairs.append({"query": q, "positive": c["text"], "negatives": negs, "doc_id": c["doc_id"], "chunk_id": c["chunk_id"]})
            stats["kept"] += 1
    docs = sorted({p["doc_id"] for p in pairs})
    random.shuffle(docs)
    n_val = max(1, int(len(docs) * 0.15)) if len(docs) > 2 else 0
    val_docs = set(docs[:n_val])
    train = [p for p in pairs if p["doc_id"] not in val_docs]
    val = [p for p in pairs if p["doc_id"] in val_docs]
    d = out_dir()
    for name, rows in (("pairs_train.jsonl", train), ("pairs_val.jsonl", val)):
        with open(d / name, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    stats.update({"train_pairs": len(train), "val_pairs": len(val), "train_docs": len(docs) - n_val, "val_docs": n_val, "collections": collections})
    (d / "pairs_stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--collections", nargs="+", default=["regulatory", "internal"])
    p.add_argument("--queries-per-chunk", type=int, default=None)
    a = p.parse_args()
    print(json.dumps(run(a.collections, a.queries_per_chunk), indent=2))


if __name__ == "__main__":
    main()
