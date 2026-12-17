"""Knowledge-base tools: hybrid search and document comparison."""
from __future__ import annotations

import difflib
import re

from cofoundr.rag.retriever import get_retriever


def search_documents(query: str, collection: str | None = None, language: str | None = None, doc_type: str | None = None,
                     top_k: int = 5, mode: str = "hybrid_rerank") -> dict:
    """Hybrid search (semantic + keyword) over the knowledge base, with metadata filters."""
    if not query or len(query) > 500:
        raise ValueError("query must be between 1 and 500 characters")
    if collection not in (None, "", "regulatory", "internal"):
        raise ValueError("collection must be 'regulatory' or 'internal'")
    if not 1 <= int(top_k) <= 20:
        raise ValueError("top_k must be between 1 and 20")
    r = get_retriever()
    results = r.search(query, int(top_k), mode, {"collection": collection, "language": language, "doc_type": doc_type})
    for i, res in enumerate(results, start=1):
        res["citation"] = f"[{i}] {res['title']}, p. {res['page']}"
    return {"query": query, "filters": {"collection": collection, "language": language, "doc_type": doc_type}, "mode": mode,
            "results": results, "n_indexed_chunks": len(r.chunks)}


def _sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text)
    return [s.strip() for s in re.split(r"(?<=[.!?;:])\s+", text) if len(s.strip()) > 3]


def _full_text(doc_id: str, chunks: list[dict]) -> str:
    """Full document text re-extracted from the source file (chunks overlap, so they are not concatenated)."""
    from pathlib import Path

    from cofoundr.rag.chunking import extract_pages, normalize
    from cofoundr.rag.index import load_manifests

    for row in load_manifests():
        if row["doc_id"] == doc_id and Path(row["path"]).exists():
            return " ".join(normalize(p) for p in extract_pages(Path(row["path"])))
    return " ".join(c["text"] for c in chunks)


def compare_documents(doc_id_a: str, doc_id_b: str) -> dict:
    """Sentence-level comparison of two documents (e.g. two versions of a pricing grid or a law)."""
    r = get_retriever()
    a, b = r.document_text(doc_id_a), r.document_text(doc_id_b)
    if not a or not b:
        missing = [d for d, c in ((doc_id_a, a), (doc_id_b, b)) if not c]
        raise ValueError(f"Unknown document(s): {missing}")
    sa, sb = _sentences(_full_text(doc_id_a, a)), _sentences(_full_text(doc_id_b, b))
    sm = difflib.SequenceMatcher(a=sa, b=sb, autojunk=False)
    changes = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        changes.append({"type": {"replace": "modified", "delete": "removed", "insert": "added"}[tag],
                        "before": " ".join(sa[i1:i2]), "after": " ".join(sb[j1:j2])})
    num = re.compile(r"\d+(?:[.,]\d+)?\s?(?:%|TND|DT|jours|days|mois|months)?")
    numeric = []
    for ch in changes:
        if ch["type"] == "modified":
            na, nb = num.findall(ch["before"]), num.findall(ch["after"])
            if na != nb:
                numeric.append({"before": na, "after": nb, "context": ch["after"][:160]})
    meta = lambda c: {k: c[0][k] for k in ("doc_id", "title", "version", "date_publication", "status")}  # noqa: E731
    return {"document_a": meta(a), "document_b": meta(b), "similarity": round(sm.ratio(), 3), "n_changes": len(changes),
            "changes": changes[:30], "numeric_changes": numeric}


def list_documents() -> list[dict]:
    return get_retriever().documents()
