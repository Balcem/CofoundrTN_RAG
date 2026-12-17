"""Stage 5 - train: baseline (logistic regression) vs XGBoost with cross-validation, tracked in MLflow.

* Cross-validation on the training set only (TimeSeriesSplit for a temporal split, StratifiedKFold otherwise).
* The decision threshold is chosen on the out-of-fold predictions (best F1), never on the test set.
* Every model is an MLflow run (params, CV metrics, git commit, data hash); the candidate
  (params.train.candidate) is registered in the MLflow Model Registry as a new version.
  The evaluate stage then gives it the alias "staging" if it passes the quality gate.

Outputs: models/churn/model.joblib (candidate), models/churn/model_meta.json, reports/train_metrics.json"""
from __future__ import annotations

import hashlib
import subprocess
from datetime import UTC, datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from cofoundr.config import ROOT
from cofoundr.pipeline.common import log, model_dir, params, path, write_json


def build_model(name: str, cfg: dict, y: np.ndarray):
    if name == "logistic_regression":
        c = cfg["logistic_regression"]
        return make_pipeline(StandardScaler(), LogisticRegression(C=c["C"], max_iter=c["max_iter"], class_weight="balanced"))
    spw = float((y == 0).sum() / max((y == 1).sum(), 1))
    return XGBClassifier(**cfg["xgboost"], eval_metric="logloss", scale_pos_weight=spw, random_state=cfg["seed"], n_jobs=2)


def folds(df: pd.DataFrame, k: int, strategy: str, seed: int):
    if strategy == "temporal":
        return TimeSeriesSplit(n_splits=k).split(df)
    return StratifiedKFold(n_splits=k, shuffle=True, random_state=seed).split(df, df.is_churn)


def best_threshold(y: np.ndarray, proba: np.ndarray) -> float:
    grid = np.linspace(0.1, 0.9, 33)
    return float(grid[int(np.argmax([f1_score(y, (proba >= t).astype(int), zero_division=0) for t in grid]))])


def cross_validate(name: str, df: pd.DataFrame, features: list[str], cfg: dict, strategy: str) -> dict:
    rows, oof_y, oof_p = [], [], []
    for tr_idx, va_idx in folds(df, cfg["cv_folds"], strategy, cfg["seed"]):
        tr, va = df.iloc[tr_idx], df.iloc[va_idx]
        if tr.is_churn.nunique() < 2 or va.is_churn.nunique() < 2:
            continue
        m = build_model(name, cfg, tr.is_churn.to_numpy())
        m.fit(tr[features], tr.is_churn)
        p = m.predict_proba(va[features])[:, 1]
        rows.append({"roc_auc": roc_auc_score(va.is_churn, p), "pr_auc": average_precision_score(va.is_churn, p)})
        oof_y.append(va.is_churn.to_numpy())
        oof_p.append(p)
    r = pd.DataFrame(rows)
    y, p = np.concatenate(oof_y), np.concatenate(oof_p)
    thr = best_threshold(y, p)
    return {"cv_roc_auc_mean": float(r.roc_auc.mean()), "cv_roc_auc_std": float(r.roc_auc.std(ddof=0)),
            "cv_pr_auc_mean": float(r.pr_auc.mean()), "cv_pr_auc_std": float(r.pr_auc.std(ddof=0)),
            "cv_f1_at_threshold": float(f1_score(y, (p >= thr).astype(int), zero_division=0)),
            "threshold": thr, "n_folds": len(rows)}


def log_sklearn_model(mlflow, model, **kw):
    """mlflow.sklearn.log_model across MLflow 3.x: recent versions serialise with skops and need the
    XGBoost classes declared as trusted."""
    import inspect

    if "skops_trusted_types" in inspect.signature(mlflow.sklearn.log_model).parameters:
        kw["skops_trusted_types"] = ["xgboost.core.Booster", "xgboost.sklearn.XGBClassifier"]
    return mlflow.sklearn.log_model(model, name="model", **kw)


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=5).stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def file_md5(p) -> str:
    return hashlib.md5(path(p).read_bytes()).hexdigest()


def run() -> dict:
    from cofoundr.monitoring.tracking import mlflow_setup

    P = params()
    cfg, features = P["train"], P["features"]["list"]
    strategy = P["split"]["strategy"]
    df = pd.read_csv(path("data/processed/train.csv"))
    if strategy == "temporal":
        df = df.sort_values("ref_month", kind="stable").reset_index(drop=True)
    data_md5 = file_md5("data/processed/train.csv")
    mlflow = mlflow_setup(cfg["experiment"])
    __import__("mlflow.sklearn")  # sklearn flavor for every model: the serving API loads it with mlflow.sklearn

    results, meta = {}, None
    for name in ["logistic_regression", "xgboost"]:
        cv = cross_validate(name, df, features, cfg, strategy)
        model = build_model(name, cfg, df.is_churn.to_numpy())
        model.fit(df[features], df.is_churn)
        is_candidate = name == cfg["candidate"]
        with mlflow.start_run(run_name=f"{name}{'-candidate' if is_candidate else '-baseline'}") as run:
            mlflow.set_tags({"pipeline": "dvc", "stage": "train", "role": "candidate" if is_candidate else "baseline",
                             "git_commit": git_commit(), "data_md5": data_md5, "data_source": P["data"]["source"]})
            hp = cfg[name]
            mlflow.log_params({"model": name, "cv_folds": cfg["cv_folds"], "cv_strategy": strategy, "n_train": len(df),
                               "features": ",".join(features), "threshold": cv["threshold"], **{f"hp_{k}": v for k, v in hp.items()}})
            mlflow.log_metrics({k: v for k, v in cv.items() if k not in ("threshold", "n_folds")})
            version = None
            if is_candidate:
                info = log_sklearn_model(mlflow, model, registered_model_name=P["registry"]["model_name"],
                                                input_example=df[features].head(3))
                version = getattr(info, "registered_model_version", None)
                if version:
                    from mlflow import MlflowClient

                    c = MlflowClient()
                    for k, v in {"threshold": cv["threshold"], "data_md5": data_md5, "git_commit": git_commit(),
                                 "features": ",".join(features), "validation_status": "pending"}.items():
                        c.set_model_version_tag(P["registry"]["model_name"], str(version), k, str(v))
            else:
                log_sklearn_model(mlflow, model)
            results[name] = {**{k: round(v, 4) if isinstance(v, float) else v for k, v in cv.items()}, "run_id": run.info.run_id}
        joblib.dump(model, model_dir() / ("model.joblib" if is_candidate else "baseline.joblib"))
        if is_candidate:
            meta = {"model": name, "threshold": cv["threshold"], "features": features, "run_id": run.info.run_id,
                    "model_name": P["registry"]["model_name"], "model_version": version, "data_md5": data_md5,
                    "data_source": P["data"]["source"], "n_train": len(df), "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
                    "cv": results[name]}
        log.info("%-20s CV ROC-AUC %.3f ± %.3f  PR-AUC %.3f  threshold %.2f", name, cv["cv_roc_auc_mean"], cv["cv_roc_auc_std"], cv["cv_pr_auc_mean"], cv["threshold"])
    write_json(model_dir() / "model_meta.json", meta)
    write_json("reports/train_metrics.json", {"candidate": cfg["candidate"], "models": results})
    return {"meta": meta, "results": results}


if __name__ == "__main__":
    run()
