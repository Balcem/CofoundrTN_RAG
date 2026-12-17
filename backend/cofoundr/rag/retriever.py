"""Hybrid retrieval: dense (Qdrant) + keyword (BM25), Reciprocal Rank Fusion,
optional cross-encoder reranking, and metadata filters."""
from __future__ import annotations

import logging
import re
import threading
import unicodedata
from functools import lru_cache

import numpy as np
from qdrant_client.http import models as qm
from rank_bm25 import BM25Okapi

from cofoundr.config import get_settings
from cofoundr.observability import retrieved_documents, search_inputs, traceable
from cofoundr.rag.embeddings import get_embedder
from cofoundr.rag.index import COLLECTION, load_index, make_client

log = logging.getLogger(__name__)
STOP = set("""le la les de des du un une et en est sont pour par dans sur au aux ce cette ces qui que quoi quel quelle
quels quelles a à il elle nous vous ils on ne pas plus ou the of and to in is are for on with by an be as at this that
what which how when who our we does do""".split())
MODES = ("dense", "bm25", "hybrid", "hybrid_rerank")
FILTER_FIELDS = ("collection", "language", "doc_type", "status", "doc_id", "family")


def tokenize(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return [t for t in re.findall(r"[a-z0-9؀-ۿ]+", text) if t not in STOP and len(t) > 1]


class HybridRetriever:
    def __init__(self, embedder=None, reranker=None) -> None:
        """Default: load the persisted index. With `embedder`, the corpus is re-embedded in memory
        (used to compare a fine-tuned model with the base model). `reranker` overrides the cross-encoder."""
        self.settings = get_settings()
        self.chunks, vectors, self.meta = load_index()
        if embedder is not None:
            self.embedder = embedder
            vectors = embedder.embed_documents([c["text"] for c in self.chunks])
            self.meta = {**self.meta, "embedder": embedder.name}
        else:
            self.embedder = get_embedder(self.meta.get("embedder")) if self.meta else get_embedder()
        # a re-embedded corpus always lives in memory, never overwriting the server collection
        self.client = make_client(self.chunks, vectors, in_memory=embedder is not None) if self.chunks else None
        self.bm25 = BM25Okapi([tokenize(c["text"] + " " + c["title"]) for c in self.chunks]) if self.chunks else None
        self.by_id = {c["chunk_id"]: c for c in self.chunks}
        self._reranker = reranker
        self._reranker_failed = False

    # ------------------------------------------------------------------ filters
    @staticmethod
    def _match(chunk: dict, filters: dict) -> bool:
        for k, v in filters.items():
            if v in (None, "", []):
                continue
            vals = v if isinstance(v, list) else [v]
            if chunk.get(k) not in vals:
                return False
        return True

    def _qfilter(self, filters: dict) -> qm.Filter | None:
        must = [qm.FieldCondition(key="company_id", match=qm.MatchValue(value=self.settings.company_id))]
        for k, v in filters.items():
            if v in (None, "", []):
                continue
            must.append(qm.FieldCondition(key=k, match=qm.MatchAny(any=v) if isinstance(v, list) else qm.MatchValue(value=v)))
        return qm.Filter(must=must)

    # ---------------------------------------------------------------- retrieval
    def dense(self, query: str, k: int, filters: dict) -> list[tuple[str, float]]:
        if not self.client:
            return []
        vec = self.embedder.embed_query(query)
        res = self.client.query_points(COLLECTION, query=vec.tolist(), query_filter=self._qfilter(filters), limit=k, with_payload=["chunk_id"])
        return [(p.payload["chunk_id"], float(p.score)) for p in res.points]

    def keyword(self, query: str, k: int, filters: dict) -> list[tuple[str, float]]:
        if not self.bm25:
            return []
        scores = self.bm25.get_scores(tokenize(query))
        order = np.argsort(-scores)
        out = []
        for i in order:
            if scores[i] <= 0:
                break
            if self._match(self.chunks[i], filters):
                out.append((self.chunks[i]["chunk_id"], float(scores[i])))
            if len(out) >= k:
                break
        return out

    @staticmethod
    def rrf(rankings: list[list[tuple[str, float]]], k: int = 60) -> list[tuple[str, float]]:
        fused: dict[str, float] = {}
        for ranking in rankings:
            for rank, (cid, _) in enumerate(ranking):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (k + rank + 1)
        return sorted(fused.items(), key=lambda x: -x[1])

    def _get_reranker(self):
        if self._reranker is None and not self._reranker_failed:
            name = self.settings.reranker_model
            champion = self.settings.models_dir / "reranker" / "champion.txt"
            if champion.exists():
                name = champion.read_text().strip()
            if not name:
                self._reranker_failed = True
                return None
            try:
                from sentence_transformers import CrossEncoder

                self._reranker = CrossEncoder(name)
            except Exception as exc:  # noqa: BLE001
                log.warning("Reranker unavailable (%s); hybrid_rerank falls back to hybrid.", exc)
                self._reranker_failed = True
        return self._reranker

    @traceable(name="rag.search", run_type="retriever", process_inputs=search_inputs, process_outputs=retrieved_documents)
    def search(self, query: str, k: int | None = None, mode: str = "hybrid_rerank", filters: dict | None = None) -> list[dict]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        k = k or self.settings.get("rag", "top_k")
        cand = self.settings.get("rag", "candidate_k")
        filters = {key: v for key, v in (filters or {}).items() if key in FILTER_FIELDS}
        if mode == "dense":
            ranked = self.dense(query, k, filters)
        elif mode == "bm25":
            ranked = self.keyword(query, k, filters)
        else:
            ranked = self.rrf([self.dense(query, cand, filters), self.keyword(query, cand, filters)], self.settings.get("rag", "rrf_k"))
            if mode == "hybrid_rerank":
                reranker = self._get_reranker()
                if reranker is not None and ranked:
                    top = ranked[:cand]
                    scores = reranker.predict([(query, self.by_id[c]["text"]) for c, _ in top])
                    ranked = sorted(zip([c for c, _ in top], map(float, scores)), key=lambda x: -x[1])
        results = []
        for cid, score in ranked[:k]:
            c = self.by_id[cid]
            results.append({**{f: c.get(f) for f in ("chunk_id", "doc_id", "title", "page", "collection", "doc_type", "language",
                                                     "version", "status", "date_publication", "official_ref", "source_url")},
                            "score": round(score, 4), "text": c["text"]})
        return results

    def documents(self) -> list[dict]:
        docs: dict[str, dict] = {}
        for c in self.chunks:
            d = docs.setdefault(c["doc_id"], {f: c.get(f) for f in ("doc_id", "title", "collection", "doc_type", "language", "version",
                                                                    "status", "date_publication", "family", "official_ref", "source_url")} | {"chunks": 0, "pages": 0})
            d["chunks"] += 1
            d["pages"] = max(d["pages"], c["page"])
        return sorted(docs.values(), key=lambda d: (d["collection"], d["doc_id"]))

    def document_text(self, doc_id: str) -> list[dict]:
        return sorted([c for c in self.chunks if c["doc_id"] == doc_id], key=lambda c: c["position"])


_retriever_lock = threading.Lock()


@lru_cache
def _cached() -> HybridRetriever:
    return HybridRetriever()


def get_retriever() -> HybridRetriever:
    with _retriever_lock:
        return _cached()


def reload_retriever() -> HybridRetriever:
    with _retriever_lock:
        _cached.cache_clear()
        return _cached()
