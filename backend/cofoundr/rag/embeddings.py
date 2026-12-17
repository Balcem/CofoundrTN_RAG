"""Embedding backends.

* sentence-transformers (default): multilingual model such as intfloat/multilingual-e5-small
  or BAAI/bge-m3, or a fine-tuned model directory produced by cofoundr.finetune.
* hashing: dependency-free fallback (character n-gram hashing). Used automatically
  when the model cannot be loaded (offline machine, CI), so the system always runs.
"""
from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

import numpy as np

from cofoundr.config import get_settings

log = logging.getLogger(__name__)


class HashingEmbedder:
    def __init__(self, dim: int = 1024) -> None:
        from sklearn.feature_extraction.text import HashingVectorizer

        self.dim = dim
        self.name = f"hashing-char-ngrams-{dim}"
        self._char = HashingVectorizer(analyzer="char_wb", ngram_range=(3, 5), n_features=dim, alternate_sign=False, norm=None, strip_accents="unicode", lowercase=True)
        self._word = HashingVectorizer(analyzer="word", ngram_range=(1, 2), n_features=dim, alternate_sign=False, norm=None, strip_accents="unicode", lowercase=True)

    def _encode(self, texts: list[str]) -> np.ndarray:
        x = self._char.transform(texts).toarray() + 2.0 * self._word.transform(texts).toarray()
        x = np.log1p(x)
        n = np.linalg.norm(x, axis=1, keepdims=True)
        return (x / np.maximum(n, 1e-9)).astype(np.float32)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode([text])[0]


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.name = model_name
        self.dim = self.model.get_sentence_embedding_dimension()
        lower = model_name.lower()
        self.q_prefix, self.d_prefix = ("query: ", "passage: ") if "e5" in lower else ("", "")

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self.model.encode([self.d_prefix + t for t in texts], batch_size=32, normalize_embeddings=True,
                                 show_progress_bar=len(texts) > 200).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self.model.encode([self.q_prefix + text], normalize_embeddings=True)[0].astype(np.float32)


def resolve_model_name() -> str:
    """Use the fine-tuned model if it was promoted to champion, else the configured model."""
    s = get_settings()
    champion = s.models_dir / "embeddings" / "champion.txt"
    if champion.exists():
        path = champion.read_text().strip()
        if Path(path).exists():
            return path
    return s.embedding_model


@lru_cache
def get_embedder(name: str | None = None):
    s = get_settings()
    if name and name.startswith("hashing-char-ngrams-"):
        return HashingEmbedder(int(name.rsplit("-", 1)[1]))
    if s.embedding_backend == "hashing":
        return HashingEmbedder()
    model = name or resolve_model_name()
    try:
        return SentenceTransformerEmbedder(model)
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not load embedding model %s (%s). Falling back to hashing embeddings.", model, exc)
        return HashingEmbedder()
