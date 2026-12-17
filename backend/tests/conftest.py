"""Builds a complete, isolated environment (database, documents, index, churn model)
in a temporary DATA_DIR, using offline components only (hashing embeddings, no LLM)."""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

_tmp = tempfile.mkdtemp(prefix="cofoundr-test-")
os.environ["DATA_DIR"] = _tmp
os.environ["EMBEDDING_BACKEND"] = "hashing"
os.environ["LLM_API_KEY"] = ""
os.environ["LLM_BASE_URL"] = ""
os.environ["TOOL_TRANSPORT"] = "local"
os.environ.pop("DATABASE_URL", None)
os.environ.pop("QDRANT_URL", None)
os.environ["MLFLOW_TRACKING_URI"] = "sqlite:///" + (Path(_tmp) / "mlflow.db").resolve().as_posix()
# MLOps pipeline and serving API: everything in the temporary folder, not in the repository
os.environ["PIPELINE_WORKDIR"] = _tmp
os.environ["APP_ENV"] = "test"
os.environ["MODEL_SOURCE"] = "mlflow"
os.environ["MODEL_PATH"] = str(Path(_tmp) / "models" / "production" / "model.joblib")
os.environ["PREDICTION_LOG_DIR"] = str(Path(_tmp) / "monitoring")
os.environ["MONITORING_REPORT"] = str(Path(_tmp) / "reports" / "monitoring" / "latest_test.json")
os.environ.setdefault("MLFLOW_ENABLE_TELEMETRY", "false")
os.environ.setdefault("DO_NOT_TRACK", "1")
# RAG corpus: the internal PDFs shipped in corpus/internal, copied so tests never touch the repository.
# Regulatory PDFs are left out on purpose: tests must not depend on which official PDFs were downloaded.
_corpus = Path(_tmp) / "corpus"
shutil.copytree(Path(__file__).resolve().parents[2] / "corpus" / "internal", _corpus / "internal")
os.environ["CORPUS_DIR"] = str(_corpus)
os.environ["LANGSMITH_TRACING"] = "false"
sys.path.insert(0, str(Path(__file__).parent))


@pytest.fixture(scope="session", autouse=True)
def environment():
    from cofoundr.data.generator import Generator
    from cofoundr.ml.train_churn import train
    from cofoundr.rag.index import ingest_all

    Generator().run(reset=True)
    ingest_all()
    train("nexaflow")
    yield Path(_tmp)


@pytest.fixture(scope="session")
def pipeline_artifacts(environment):
    """Runs the DVC pipeline stages once (in the temporary folder) and promotes the candidate."""
    import importlib

    from cofoundr.pipeline import STAGES, registry

    for stage in STAGES:
        importlib.import_module(f"cofoundr.pipeline.{stage}").run()
    registry.promote(force=True)
    return environment
