"""MLflow setup shared by training, fine-tuning and evaluation."""
from __future__ import annotations

import logging
import os
from pathlib import Path

from cofoundr.config import get_settings

os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_ENABLE_TELEMETRY", "false")
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
logging.getLogger("mlflow").setLevel(logging.WARNING)


def mlflow_setup(experiment: str):
    import mlflow

    s = get_settings()
    mlflow.set_tracking_uri(s.mlflow_uri)
    if mlflow.get_experiment_by_name(experiment) is None:
        artifacts = s.mlflow_artifacts
        location = artifacts if "://" in artifacts else Path(artifacts).resolve().as_uri()
        if s.mlflow_uri.startswith("http"):
            location = None  # the tracking server decides
        mlflow.create_experiment(experiment, artifact_location=location)
    mlflow.set_experiment(experiment)
    return mlflow


def registry_overview() -> list[dict]:
    """Registered models with their versions and aliases (for the MLOps page)."""
    try:
        import mlflow
        from mlflow import MlflowClient

        mlflow.set_tracking_uri(get_settings().mlflow_uri)
        client = MlflowClient()
        out = []
        for rm in client.search_registered_models():
            versions = client.search_model_versions(f"name='{rm.name}'")
            out.append({"name": rm.name, "aliases": dict(rm.aliases or {}),
                        "versions": [{"version": v.version, "run_id": v.run_id, "status": v.status,
                                      "created": v.creation_timestamp} for v in sorted(versions, key=lambda v: -int(v.version))]})
        return out
    except Exception as exc:  # noqa: BLE001
        return [{"error": str(exc)}]


def recent_runs(max_results: int = 20) -> list[dict]:
    try:
        import mlflow

        mlflow.set_tracking_uri(get_settings().mlflow_uri)
        df = mlflow.search_runs(search_all_experiments=True, max_results=max_results, order_by=["start_time DESC"])
        if df.empty:
            return []
        exps = {e.experiment_id: e.name for e in mlflow.search_experiments()}
        rows = []
        for _, r in df.iterrows():
            rows.append({"run_id": r.run_id, "experiment": exps.get(r.experiment_id, r.experiment_id), "name": r.get("tags.mlflow.runName"),
                         "start_time": str(r.start_time), "status": r.status,
                         "metrics": {k[8:]: round(float(v), 4) for k, v in r.items() if k.startswith("metrics.") and v == v}})
        return rows
    except Exception as exc:  # noqa: BLE001
        return [{"error": str(exc)}]
