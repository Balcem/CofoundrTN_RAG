"""Document index: chunks + vectors persisted on disk, served by Qdrant.

* With QDRANT_URL (Docker): vectors live in the Qdrant server.
* Without: the persisted index (chunks.jsonl + vectors.npy) is loaded into an
  in-memory Qdrant instance in each process (API, MCP server, evaluation), which
  avoids file locks of the embedded mode.
"""
from __future__ import annotations

import csv
import json
import logging
import threading
import uuid
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from cofoundr.config import get_settings
from cofoundr.rag.chunking import chunk_document, extract_pages, guess_doc_type, guess_language
from cofoundr.rag.embeddings import get_embedder

log = logging.getLogger(__name__)
COLLECTION = "cofoundr_docs"
_lock = threading.Lock()


def index_dir() -> Path:
    p = get_settings().data_dir / "index"
    p.mkdir(parents=True, exist_ok=True)
    return p


def corpus_folders() -> list[Path]:
    """Folders whose manifest.csv lists indexable documents: the shipped corpus (corpus/internal,
    corpus/regulatory, tracked in git) then the UI uploads (data/docs/uploads). A legacy
    data/docs/<collection> folder is still read when the corpus folder has no manifest."""
    s = get_settings()
    folders = []
    for sub in ("internal", "regulatory"):
        shipped = s.corpus_dir / sub
        folders.append(shipped if (shipped / "manifest.csv").exists() else s.docs_dir / sub)
    folders.append(s.docs_dir / "uploads")
    return folders


def load_manifests(include_missing: bool = False) -> list[dict]:
    """Documents listed in the manifests. A listed file that is not on disk (e.g. a regulatory PDF not
    downloaded yet) is skipped, unless include_missing (then r["present"] says whether it is there)."""
    rows = []
    for folder in corpus_folders():
        mf = folder / "manifest.csv"
        if mf.exists():
            for r in csv.DictReader(mf.open(encoding="utf-8")):
                r["path"] = str(folder / r["filename"])
                r["present"] = Path(r["path"]).exists()
                if r["present"] or include_missing:
                    rows.append(r)
    return rows


def build_chunks(manifest: list[dict]) -> list[dict]:
    s = get_settings()
    size, overlap = s.get("rag", "chunk_size"), s.get("rag", "chunk_overlap")
    out = []
    for doc in manifest:
        try:
            pages = extract_pages(Path(doc["path"]))
        except Exception as exc:  # noqa: BLE001
            log.warning("Cannot read %s: %s", doc["path"], exc)
            continue
        full = "\n".join(pages)
        doc_type = doc.get("doc_type") or guess_doc_type(doc.get("title", ""), full)
        language = doc.get("language") or guess_language(full)
        for c in chunk_document(doc["doc_id"], pages, size, overlap):
            out.append({
                "chunk_id": c.chunk_id, "doc_id": doc["doc_id"], "title": doc.get("title", doc["doc_id"]), "page": c.page,
                "position": c.position, "text": c.text, "collection": doc.get("collection", "internal"), "doc_type": doc_type,
                "language": language, "version": doc.get("version", ""), "status": doc.get("status", ""),
                "date_publication": doc.get("date_publication", ""), "family": doc.get("family", doc["doc_id"]),
                "official_ref": doc.get("official_ref", ""), "source_url": doc.get("source_url", ""),
                "company_id": s.company_id,
            })
    return out


def save_index(chunks: list[dict], vectors: np.ndarray, embedder_name: str) -> None:
    d = index_dir()
    with open(d / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    np.save(d / "vectors.npy", vectors)
    (d / "index_meta.json").write_text(json.dumps({"embedder": embedder_name, "dim": int(vectors.shape[1]) if len(vectors) else 0,
                                                   "n_chunks": len(chunks)}, indent=2))


def load_index() -> tuple[list[dict], np.ndarray, dict]:
    d = index_dir()
    if not (d / "chunks.jsonl").exists():
        return [], np.zeros((0, 1), dtype=np.float32), {}
    chunks = [json.loads(line) for line in (d / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    return chunks, np.load(d / "vectors.npy"), json.loads((d / "index_meta.json").read_text())


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def make_client(chunks: list[dict], vectors: np.ndarray, force_upload: bool = False, in_memory: bool = False) -> QdrantClient | None:
    if len(chunks) == 0:
        return None
    s = get_settings()
    server = bool(s.qdrant_url) and not in_memory
    client = QdrantClient(url=s.qdrant_url) if server else QdrantClient(":memory:")
    dim = int(vectors.shape[1])
    exists = client.collection_exists(COLLECTION)
    if exists and not force_upload and server:
        info = client.get_collection(COLLECTION)
        if info.points_count == len(chunks):
            return client
    if exists:
        client.delete_collection(COLLECTION)
    client.create_collection(COLLECTION, vectors_config=qm.VectorParams(size=dim, distance=qm.Distance.COSINE))
    if server:  # payload indexes only matter on the Qdrant server
        for field in ("collection", "language", "doc_type", "status", "company_id", "doc_id"):
            client.create_payload_index(COLLECTION, field, qm.PayloadSchemaType.KEYWORD)
    for i in range(0, len(chunks), 256):
        batch = chunks[i:i + 256]
        client.upsert(COLLECTION, points=[qm.PointStruct(id=_point_id(c["chunk_id"]), vector=vectors[i + j].tolist(), payload=c)
                                          for j, c in enumerate(batch)])
    return client


def ingest_all(embedder_name: str | None = None) -> dict:
    """Full (re)indexing of every document listed in the manifests."""
    manifest = load_manifests()
    chunks = build_chunks(manifest)
    emb = get_embedder(embedder_name)
    vectors = emb.embed_documents([c["text"] for c in chunks]) if chunks else np.zeros((0, emb.dim), dtype=np.float32)
    with _lock:
        save_index(chunks, vectors, emb.name)
        make_client(chunks, vectors, force_upload=True)
    stats: dict[str, int] = {}
    for c in chunks:
        stats[c["collection"]] = stats.get(c["collection"], 0) + 1
    return {"documents": len(manifest), "chunks": len(chunks), "by_collection": stats, "embedder": emb.name}


def add_uploaded_document(path: Path, title: str, collection: str = "internal", doc_type: str = "", language: str = "") -> dict:
    """Register an uploaded file in the uploads manifest and re-index."""
    import hashlib
    from datetime import date

    docs = get_settings().docs_dir / "uploads"
    docs.mkdir(parents=True, exist_ok=True)
    mf = docs / "manifest.csv"
    fields = ["doc_id", "filename", "collection", "title", "doc_type", "language", "version", "date_publication", "status",
              "family", "official_ref", "source_url", "date_retrieved", "sha256"]
    rows = list(csv.DictReader(mf.open(encoding="utf-8"))) if mf.exists() else []
    doc_id = "up_" + Path(path).stem.lower().replace(" ", "_")[:50]
    pages = extract_pages(path)
    full = "\n".join(pages)
    rows = [r for r in rows if r["doc_id"] != doc_id]
    rows.append({"doc_id": doc_id, "filename": path.name, "collection": collection, "title": title or path.stem,
                 "doc_type": doc_type or guess_doc_type(title, full), "language": language or guess_language(full), "version": "1.0",
                 "date_publication": date.today().isoformat(), "status": "in_force", "family": doc_id, "official_ref": "",
                 "source_url": "upload", "date_retrieved": date.today().isoformat(), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    with open(mf, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    result = ingest_all()
    result["doc_id"] = doc_id
    return result
