"""Train and evaluate churn models, track them in MLflow and promote the champion.

* Source "kkbox" (real data, recommended): features from the WSDM Cup 2018 v2 files.
* Source "nexaflow" (synthetic, fallback): temporal split, last N months as test set.

Models: Logistic Regression (baseline) vs XGBoost. Metrics: precision, recall,
F1, ROC-AUC, PR-AUC. SHAP global importance is logged as an artifact.
The best XGBoost run becomes the registered "champion" only if it beats the
current champion on ROC-AUC (promotion rule, proposal §14.3).

Usage:  python -m cofoundr.ml.train_churn [--source auto|kkbox|nexaflow]
"""
from __future__ import annotations

import argparse
import json
import logging
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from cofoundr.config import get_settings
from cofoundr.ml.features import FEATURES, kkbox_available, kkbox_training_set, nexaflow_training_set
from cofoundr.monitoring.tracking import mlflow_setup

log = logging.getLogger(__name__)
REGISTERED_NAME = "cofoundr-churn"


def split(df: pd.DataFrame, source: str, test_months: int) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    if source == "nexaflow":
        months = sorted(df.ref_month.unique())
        cutoff = months[-test_months]
        return df[df.ref_month < cutoff], df[df.ref_month >= cutoff], f"temporal (test = ref_month >= {cutoff})"
    tr, te = train_test_split(df, test_size=0.2, stratify=df.is_churn, random_state=42)
    return tr, te, "stratified 80/20 by user (one row per user, no leakage)"


def metrics(y: np.ndarray, proba: np.ndarray, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    return {"precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0), "roc_auc": roc_auc_score(y, proba), "pr_auc": average_precision_score(y, proba),
            "threshold": threshold, "positive_rate": float(y.mean())}


def best_threshold(y: np.ndarray, proba: np.ndarray) -> float:
    grid = np.linspace(0.1, 0.9, 33)
    return float(grid[int(np.argmax([f1_score(y, (proba >= t).astype(int), zero_division=0) for t in grid]))])


def shap_importance(model: XGBClassifier, X: pd.DataFrame) -> dict[str, float]:
    try:
        import shap

        vals = shap.TreeExplainer(model).shap_values(X)
        imp = np.abs(vals).mean(axis=0)
    except Exception as exc:  # noqa: BLE001
        log.warning("SHAP failed (%s), using gain importance", exc)
        imp = model.feature_importances_
    return {f: round(float(v), 5) for f, v in sorted(zip(X.columns, imp), key=lambda x: -x[1])}


def train(source: str = "auto") -> dict:
    s = get_settings()
    cfg = s.get("churn")
    if source == "auto":
        source = "kkbox" if kkbox_available() else "nexaflow"
    if source == "kkbox" and not kkbox_available():
        raise SystemExit("KKBox files not found in data/kkbox. Run: python -m cofoundr.data.download kkbox")
    df = kkbox_training_set() if source == "kkbox" else nexaflow_training_set()
    train_df, test_df, split_desc = split(df, source, cfg["test_months"])
    # last slice of the training set is used as validation to choose the decision threshold
    tr, val = (train_df[train_df.ref_month < sorted(train_df.ref_month.unique())[-2]], train_df[train_df.ref_month >= sorted(train_df.ref_month.unique())[-2]]) \
        if source == "nexaflow" else train_test_split(train_df, test_size=0.15, stratify=train_df.is_churn, random_state=7)
    Xtr, ytr, Xval, yval = tr[FEATURES], tr.is_churn.to_numpy(), val[FEATURES], val.is_churn.to_numpy()
    Xte, yte = test_df[FEATURES], test_df.is_churn.to_numpy()

    mlflow = mlflow_setup("churn-prediction")
    results: dict[str, dict] = {}
    models = {
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
        "xgboost": XGBClassifier(**cfg["xgboost"], eval_metric="logloss", scale_pos_weight=float((ytr == 0).sum() / max((ytr == 1).sum(), 1)),
                                 random_state=42, n_jobs=2),
    }
    trained = {}
    for name, model in models.items():
        with mlflow.start_run(run_name=f"{name}-{source}") as run:
            model.fit(Xtr, ytr)
            thr = best_threshold(yval, model.predict_proba(Xval)[:, 1])
            model.fit(pd.concat([Xtr, Xval]), np.concatenate([ytr, yval]))
            m = metrics(yte, model.predict_proba(Xte)[:, 1], thr)
            mlflow.log_params({"model": name, "source": source, "split": split_desc, "n_train": len(train_df), "n_test": len(test_df),
                               "features": ",".join(FEATURES), **({k: v for k, v in cfg["xgboost"].items()} if name == "xgboost" else {})})
            mlflow.log_metrics({k: float(v) for k, v in m.items()})
            extra = {}
            if name == "xgboost":
                imp = shap_importance(model, Xte.sample(min(len(Xte), 2000), random_state=0))
                extra["shap_importance"] = imp
                with tempfile.TemporaryDirectory() as tmp:
                    p = Path(tmp) / "shap_importance.json"
                    p.write_text(json.dumps(imp, indent=2))
                    mlflow.log_artifact(str(p))
            if name == "xgboost":
                info = mlflow.xgboost.log_model(model, name="model", registered_model_name=REGISTERED_NAME, input_example=Xte.head(3))
            else:
                info = mlflow.sklearn.log_model(model, name="model", input_example=Xte.head(3))
            results[name] = {**{k: round(float(v), 4) for k, v in m.items()}, **extra, "run_id": run.info.run_id,
                             "model_version": getattr(info, "registered_model_version", None)}
            trained[name] = (model, thr)

    promoted = promote(results["xgboost"], trained["xgboost"], source, split_desc, len(train_df), len(test_df))
    summary = {"source": source, "split": split_desc, "n_train": len(train_df), "n_test": len(test_df),
               "churn_rate_test": round(float(yte.mean()), 4), "models": results, "promoted": promoted,
               "note": "Metrics on NexaFlow are for demonstration only; use --source kkbox for reportable results." if source == "nexaflow" else
                       "Metrics computed on the real KKBox dataset."}
    (s.results_dir / "churn_results.json").write_text(json.dumps(summary, indent=2))
    return summary


def promote(result: dict, model_thr: tuple, source: str, split_desc: str, n_train: int, n_test: int) -> bool:
    """Champion/challenger: promote only if ROC-AUC improves."""
    from mlflow import MlflowClient

    s = get_settings()
    out = s.models_dir / "churn"
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / "champion.json"
    current = json.loads(meta_path.read_text()) if meta_path.exists() else None
    if current and current.get("source") == "kkbox" and source != "kkbox":
        return False  # never replace a model evaluated on real data by a synthetic one
    if current and current.get("source") == source and current["metrics"]["roc_auc"] >= result["roc_auc"]:
        return False
    model, thr = model_thr
    joblib.dump(model, out / "champion.joblib")
    meta_path.write_text(json.dumps({"source": source, "split": split_desc, "threshold": thr, "features": FEATURES, "n_train": n_train,
                                     "n_test": n_test, "metrics": {k: result[k] for k in ("precision", "recall", "f1", "roc_auc", "pr_auc")},
                                     "run_id": result["run_id"], "model_version": result.get("model_version")}, indent=2))
    if result.get("model_version"):
        client = MlflowClient()
        client.set_registered_model_alias(REGISTERED_NAME, "champion", str(result["model_version"]))
    return True


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="auto", choices=["auto", "kkbox", "nexaflow"])
    a = p.parse_args()
    summary = train(a.source)
    print(json.dumps({k: v for k, v in summary.items() if k != "models"}, indent=2))
    for name, r in summary["models"].items():
        print(f"  {name:<20} ROC-AUC={r['roc_auc']:.3f}  PR-AUC={r['pr_auc']:.3f}  F1={r['f1']:.3f}  P={r['precision']:.3f}  R={r['recall']:.3f}")


if __name__ == "__main__":
    main()
