"""MLflow Model Registry operations: staging -> production promotion, rollback, export.

Aliases used (MLflow 3 replaces the old "stages" with aliases):
  staging              last candidate that passed the quality gate (evaluate stage)
  production           version served in production
  previous-production  version served before the last promotion (rollback target)
  champion             same as production (used by the copilot app and the MLOps page)

The production model is also exported to models/production/ (fallback for the serving API when
MLflow is unreachable, and baked into the serving image by CD/CT) and to the app's champion files."""
from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime

import joblib

from cofoundr.config import get_settings
from cofoundr.pipeline.common import MODELS_DIR, log, params


def model_name() -> str:
    return params()["registry"]["model_name"]


def client():
    import mlflow
    from mlflow import MlflowClient

    mlflow.set_tracking_uri(get_settings().mlflow_uri)
    return MlflowClient()


def version_for_alias(alias: str):
    try:
        return client().get_model_version_by_alias(model_name(), alias)
    except Exception:  # noqa: BLE001  (alias not set)
        return None


def set_alias(alias: str, version) -> None:
    client().set_registered_model_alias(model_name(), alias, str(version))
    log.info("alias %s -> %s v%s", alias, model_name(), version)


def _test_auc(v) -> float | None:
    return client().get_run(v.run_id).data.metrics.get("test_roc_auc")


def status() -> dict:
    out = {"model_name": model_name(), "aliases": {}}
    for alias in ("staging", "production", "previous-production"):
        v = version_for_alias(alias)
        if v is not None:
            out["aliases"][alias] = {"version": v.version, "run_id": v.run_id, "test_roc_auc": _test_auc(v), "tags": dict(v.tags)}
    return out


def export_version(v) -> dict:
    """Download a registered version and write it where the serving API and the copilot app look."""
    import mlflow.sklearn

    model = mlflow.sklearn.load_model(f"models:/{model_name()}/{v.version}")
    tags = dict(v.tags)
    run = client().get_run(v.run_id)
    m = {k.removeprefix("test_"): round(val, 4) for k, val in run.data.metrics.items() if k.startswith("test_")}
    meta = {"model_name": model_name(), "model_version": v.version, "run_id": v.run_id, "threshold": float(tags.get("threshold", 0.5)),
            "features": tags.get("features", "").split(","), "metrics": m, "exported_at": datetime.now(UTC).isoformat(timespec="seconds")}
    prod = MODELS_DIR / "production"
    prod.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, prod / "model.joblib")
    (prod / "meta.json").write_text(json.dumps(meta, indent=2))
    # keep the copilot app (tools/churn.py) on the same production model
    app_dir = get_settings().models_dir / "churn"
    app_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(prod / "model.joblib", app_dir / "champion.joblib")
    (app_dir / "champion.json").write_text(json.dumps({
        "source": f"pipeline:{params()['data']['source']}", "split": params()["split"]["strategy"], "threshold": meta["threshold"],
        "features": meta["features"], "metrics": {k: m.get(k) for k in ("precision", "recall", "f1", "roc_auc", "pr_auc")},
        "run_id": v.run_id, "model_version": v.version}, indent=2))
    return meta


def promote(force: bool = False) -> dict:
    """staging -> production when the staging version is at least as good as production (ROC-AUC on its own test set)."""
    staging = version_for_alias("staging")
    if staging is None:
        return {"promoted": False, "reason": "no version has the alias 'staging' (run the pipeline; the gate must pass)"}
    prod = version_for_alias("production")
    if prod is not None and prod.version == staging.version:
        export_version(prod)
        return {"promoted": False, "reason": f"version {prod.version} is already in production", "version": prod.version}
    s_auc, p_auc = _test_auc(staging), (_test_auc(prod) if prod else None)
    tol = params()["evaluate"]["max_regression"]
    if not force and p_auc is not None and s_auc is not None and s_auc < p_auc - tol:
        return {"promoted": False, "reason": f"staging ROC-AUC {s_auc:.4f} < production {p_auc:.4f} - {tol}", "staging": staging.version, "production": prod.version}
    if prod is not None:
        set_alias("previous-production", prod.version)
    set_alias("production", staging.version)
    set_alias("champion", staging.version)
    meta = export_version(staging)
    return {"promoted": True, "version": staging.version, "previous": prod.version if prod else None, "staging_roc_auc": s_auc,
            "previous_roc_auc": p_auc, "exported": meta}


def rollback() -> dict:
    """production -> previous-production (model rollback; the serving API picks it up on /admin/reload)."""
    prev, prod = version_for_alias("previous-production"), version_for_alias("production")
    if prev is None:
        return {"rolled_back": False, "reason": "no 'previous-production' version"}
    set_alias("production", prev.version)
    set_alias("champion", prev.version)
    if prod is not None:
        set_alias("previous-production", prod.version)
    export_version(prev)
    return {"rolled_back": True, "production": prev.version, "replaced": prod.version if prod else None}
