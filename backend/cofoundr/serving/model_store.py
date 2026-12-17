"""Loads the model served by the API.

Order: (1) MLflow Model Registry, models:/<MODEL_NAME>@<MODEL_ALIAS> (staging uses the alias
"staging", production the alias "production"), (2) the exported file MODEL_PATH
(models/production/model.joblib, also baked into the Docker image). MODEL_SOURCE=file skips MLflow."""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import joblib

from cofoundr.config import ROOT, default_mlflow_uri, env

DEFAULT_FEATURES = ["tenure_days", "price_pct", "auto_renew", "n_cancellations", "activity_pct", "activity_trend", "discount_ratio"]


@dataclass
class LoadedModel:
    model: object
    version: str
    source: str
    threshold: float
    features: list[str] = field(default_factory=lambda: list(DEFAULT_FEATURES))
    loaded_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))
    metrics: dict = field(default_factory=dict)


class ModelStore:
    def __init__(self) -> None:
        self.name = env("MODEL_NAME", "cofoundr-churn")
        self.alias = env("MODEL_ALIAS", "production")
        self.path = Path(env("MODEL_PATH", str(ROOT / "models" / "production" / "model.joblib")))
        self.source = env("MODEL_SOURCE", "auto")  # auto | mlflow | file
        self.current: LoadedModel | None = None
        self.last_error: str | None = None
        self._lock = threading.Lock()

    def _from_mlflow(self) -> LoadedModel:
        import mlflow
        import mlflow.sklearn
        from mlflow import MlflowClient

        uri = env("MLFLOW_TRACKING_URI") or default_mlflow_uri()
        mlflow.set_tracking_uri(uri)
        v = MlflowClient().get_model_version_by_alias(self.name, self.alias)
        model = mlflow.sklearn.load_model(f"models:/{self.name}@{self.alias}")
        tags = dict(v.tags)
        feats = tags.get("features", "").split(",") if tags.get("features") else list(DEFAULT_FEATURES)
        return LoadedModel(model, str(v.version), f"mlflow:{self.name}@{self.alias}", float(tags.get("threshold", 0.5)), feats)

    def _from_file(self) -> LoadedModel:
        if not self.path.exists():
            raise FileNotFoundError(f"{self.path} not found (run the pipeline and `python manage.py promote`)")
        meta_p = self.path.with_name("meta.json")
        meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
        return LoadedModel(joblib.load(self.path), str(meta.get("model_version", "file")), f"file:{self.path.name}",
                           float(meta.get("threshold", 0.5)), meta.get("features") or list(DEFAULT_FEATURES), metrics=meta.get("metrics", {}))

    def load(self) -> LoadedModel:
        errors = []
        loaders = {"mlflow": [self._from_mlflow], "file": [self._from_file]}.get(self.source, [self._from_mlflow, self._from_file])
        for loader in loaders:
            try:
                m = loader()
                with self._lock:
                    self.current, self.last_error = m, None
                return m
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{loader.__name__}: {exc}")
        self.last_error = " | ".join(errors)
        raise RuntimeError(self.last_error)
