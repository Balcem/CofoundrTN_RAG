"""Shared helpers for the pipeline stages: params.yaml, repository paths, JSON outputs."""
from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from cofoundr.config import ROOT, env

log = logging.getLogger("cofoundr.pipeline")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

PARAMS_FILE = Path(env("PIPELINE_PARAMS", str(ROOT / "params.yaml")))
# Root of the pipeline's data/, models/ and reports/ (the repository; the tests use a temporary folder)
WORKDIR = Path(env("PIPELINE_WORKDIR", str(ROOT)))
MODELS_DIR = WORKDIR / "models"
REPORTS_DIR = WORKDIR / "reports"


@lru_cache
def params() -> dict[str, Any]:
    return yaml.safe_load(PARAMS_FILE.read_text(encoding="utf-8"))


def path(rel: str | Path) -> Path:
    """Repository-relative path (DVC runs stages from the repository root, manage.py from backend/)."""
    p = Path(rel)
    p = p if p.is_absolute() else WORKDIR / p
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def write_json(rel: str | Path, obj: Any) -> Path:
    p = path(rel)
    p.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    return p


def read_json(rel: str | Path, default: Any = None) -> Any:
    p = path(rel)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default


def model_dir() -> Path:
    d = MODELS_DIR / "churn"
    d.mkdir(parents=True, exist_ok=True)
    return d
