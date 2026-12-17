"""Stage 6 - evaluate: held-out test metrics of the candidate (and of the baseline), curves for
`dvc plots`, and the quality gate. A candidate that passes the gate gets the MLflow alias "staging".

Outputs: reports/metrics.json, reports/gate.json, reports/plots/{roc,precision_recall,confusion}.csv"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from cofoundr.pipeline.common import log, model_dir, params, path, read_json, write_json


def metrics(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    pred = (p >= thr).astype(int)
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p), "f1": f1_score(y, pred, zero_division=0),
            "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred, zero_division=0),
            "positive_rate": float(y.mean()), "predicted_positive_rate": float(pred.mean()), "threshold": thr}


def _curves(y: np.ndarray, p: np.ndarray, thr: float) -> None:
    fpr, tpr, _ = roc_curve(y, p)
    idx = np.unique(np.linspace(0, len(fpr) - 1, min(len(fpr), 200)).astype(int))
    pd.DataFrame({"fpr": fpr[idx], "tpr": tpr[idx]}).round(4).to_csv(path("reports/plots/roc.csv"), index=False)
    prec, rec, _ = precision_recall_curve(y, p)
    idx = np.unique(np.linspace(0, len(prec) - 1, min(len(prec), 200)).astype(int))
    pd.DataFrame({"recall": rec[idx], "precision": prec[idx]}).round(4).to_csv(path("reports/plots/precision_recall.csv"), index=False)
    pd.DataFrame({"actual": y, "predicted": (p >= thr).astype(int)}).to_csv(path("reports/plots/confusion.csv"), index=False)


def production_metrics(model_name: str) -> dict | None:
    """Test metrics of the version currently aliased "production" (None if there is none)."""
    try:
        from cofoundr.pipeline.registry import client, version_for_alias

        v = version_for_alias("production")
        if v is None:
            return None
        run = client().get_run(v.run_id)
        m = {k.removeprefix("test_"): val for k, val in run.data.metrics.items() if k.startswith("test_")}
        return {"version": v.version, **m} if m else {"version": v.version}
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not read the production model (%s)", exc)
        return None


def run() -> dict:
    P = params()
    cfg, features = P["evaluate"], P["features"]["list"]
    meta = read_json(model_dir() / "model_meta.json")
    test = pd.read_csv(path("data/processed/test.csv"))
    y = test.is_churn.to_numpy()
    model = joblib.load(model_dir() / "model.joblib")
    p = model.predict_proba(test[features])[:, 1]
    m = {k: round(float(v), 4) for k, v in metrics(y, p, meta["threshold"]).items()}
    tn, fp, fn, tp = confusion_matrix(y, (p >= meta["threshold"]).astype(int), labels=[0, 1]).ravel()
    out = {"candidate": meta["model"], "model_version": meta.get("model_version"), "n_test": len(test), **m,
           "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}}
    base_path = model_dir() / "baseline.joblib"
    if base_path.exists():
        bp = joblib.load(base_path).predict_proba(test[features])[:, 1]
        out["baseline"] = {k: round(float(v), 4) for k, v in metrics(y, bp, 0.5).items() if k in ("roc_auc", "pr_auc", "f1")}
    _curves(y, p, meta["threshold"])

    checks = {"min_roc_auc": m["roc_auc"] >= cfg["min_roc_auc"], "min_pr_auc": m["pr_auc"] >= cfg["min_pr_auc"]}
    if "baseline" in out:
        checks["beats_baseline"] = m["roc_auc"] >= out["baseline"]["roc_auc"] - 0.01 or meta["model"] == "logistic_regression"
    prod = production_metrics(P["registry"]["model_name"])
    gate = {"passed": all(checks.values()), "checks": checks, "thresholds": cfg, "candidate_version": meta.get("model_version"),
            "production": prod,
            "better_than_production": None if not prod or "roc_auc" not in prod else bool(m["roc_auc"] >= prod["roc_auc"] - cfg["max_regression"])}

    if meta.get("model_version"):
        try:
            import mlflow

            from cofoundr.pipeline.registry import client, set_alias

            c = client()  # also sets the tracking URI, before start_run (never the ./mlruns default)
            with mlflow.start_run(run_id=meta["run_id"]):
                mlflow.log_metrics({f"test_{k}": v for k, v in m.items()})
            c.set_model_version_tag(P["registry"]["model_name"], str(meta["model_version"]), "validation_status", "passed" if gate["passed"] else "failed")
            if gate["passed"]:
                set_alias("staging", meta["model_version"])
                gate["staging_alias"] = f"version {meta['model_version']}"
        except Exception as exc:  # noqa: BLE001
            log.warning("MLflow update skipped (%s)", exc)
    write_json("reports/metrics.json", out)
    write_json("reports/gate.json", gate)
    log.info("test ROC-AUC %.3f  PR-AUC %.3f  F1 %.3f  -> gate %s", m["roc_auc"], m["pr_auc"], m["f1"], "PASSED" if gate["passed"] else "FAILED")
    return {"metrics": out, "gate": gate}


if __name__ == "__main__":
    run()
