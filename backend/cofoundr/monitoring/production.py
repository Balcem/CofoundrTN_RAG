"""Production monitoring of the served churn model (MLOps course, step 9).

Reads the prediction and feedback logs written by the serving API and compares them with the
reference window (params.yaml monitoring.reference: the test set by default, or the training set):

* data drift: PSI + Kolmogorov-Smirnov per feature (Evidently HTML report when installed)
* prediction drift: PSI of the predicted probabilities vs the model's probabilities on the test set
* live performance: ROC-AUC, PR-AUC, F1, precision, recall on predictions that received a label
* decision: retrain_recommended + reasons (used by the Prefect monitoring flow and the CT workflow)

Outputs: reports/monitoring/latest_<env>.json (also exposed as Prometheus gauges by the API),
history_<env>.jsonl, monitoring_report_<env>.md, evidently_<env>.html

Usage: python manage.py monitor [--env prod] [--last 2000]"""
from __future__ import annotations

import json
import time
from datetime import UTC, datetime

import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from cofoundr.pipeline.common import MODELS_DIR, REPORTS_DIR, params, path
from cofoundr.serving.logs import feedback_log_path, prediction_log_path


def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float | None:
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    if len(ref) < 10 or len(cur) < 10:
        return None
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # (almost) constant or binary feature: compare category shares
        cats = np.union1d(np.unique(ref), np.unique(cur))
        r = np.array([(ref == c).mean() for c in cats])
        c = np.array([(cur == c).mean() for c in cats])
    else:
        edges[0], edges[-1] = -np.inf, np.inf
        r, c = np.histogram(ref, edges)[0] / len(ref), np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return round(float(np.sum((c - r) * np.log(c / r))), 4)


def read_jsonl(p) -> pd.DataFrame:
    if not p.exists():
        return pd.DataFrame()
    rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    return pd.DataFrame(rows)


def _reference_model():
    for p in (MODELS_DIR / "production" / "model.joblib", MODELS_DIR / "churn" / "model.joblib"):
        if p.exists():
            return joblib.load(p)
    return None


def run(env: str = "prod", last: int = 2000) -> dict:
    P = params()
    cfg, features = P["monitoring"], P["features"]["list"]
    ref = pd.read_csv(path(f"data/processed/{cfg.get('reference', 'test')}.csv"))
    preds = read_jsonl(prediction_log_path(env))
    now = datetime.now(UTC)
    report: dict = {"env": env, "generated_at": now.isoformat(timespec="seconds"), "generated_ts": time.time(), "n_reference": len(ref),
                    "n_predictions": int(len(preds)), "thresholds": cfg}
    if preds.empty:
        report.update({"status": "no predictions logged yet", "drift_detected": 0, "retrain_recommended": 0, "feature_drift": []})
        _write(env, report)
        return report
    preds = preds.tail(last)
    cur = pd.DataFrame(list(preds.features))
    report["window"] = [preds.ts.iloc[0], preds.ts.iloc[-1]]
    rows = []
    for f in features:
        a, b = ref[f].to_numpy(float), cur[f].to_numpy(float)
        v = psi(a, b)
        ks = ks_2samp(a, b) if len(b) >= 10 else None
        drift = v is not None and (v > cfg["psi_threshold"] or (ks is not None and ks.pvalue < cfg["ks_pvalue"] and v > cfg["psi_threshold"] / 2))
        rows.append({"feature": f, "psi": v, "ks_statistic": round(float(ks.statistic), 4) if ks else None,
                     "ks_pvalue": float(f"{ks.pvalue:.3g}") if ks else None, "reference_mean": round(float(a.mean()), 4),
                     "current_mean": round(float(b.mean()), 4), "drift": bool(drift)})
    report["feature_drift"] = rows
    report["drifted_features"] = [r["feature"] for r in rows if r["drift"]]
    report["drift_share"] = round(len(report["drifted_features"]) / len(features), 3)
    report["drift_detected"] = int(report["drift_share"] >= cfg["drift_share_retrain"])

    model = _reference_model()
    if model is not None:
        test = pd.read_csv(path("data/processed/test.csv"))
        report["prediction_psi"] = psi(model.predict_proba(test[features])[:, 1], preds.churn_probability.to_numpy(float))
    report["predicted_churn_rate"] = round(float(preds.churn.mean()), 4)
    report["reference_churn_rate"] = round(float(ref.is_churn.mean()), 4)

    fb = read_jsonl(feedback_log_path(env))
    perf = None
    if not fb.empty:
        j = preds.merge(fb.drop_duplicates("request_id", keep="last"), on="request_id")
        report["n_labelled"] = int(len(j))
        if len(j) >= cfg["min_labels_for_performance"] and j.actual_churn.nunique() == 2:
            y, p, yhat = j.actual_churn.to_numpy(), j.churn_probability.to_numpy(float), j.churn.astype(int).to_numpy()
            perf = {"roc_auc": round(roc_auc_score(y, p), 4), "pr_auc": round(average_precision_score(y, p), 4), "f1": round(f1_score(y, yhat), 4),
                    "precision": round(precision_score(y, yhat, zero_division=0), 4), "recall": round(recall_score(y, yhat, zero_division=0), 4),
                    "actual_churn_rate": round(float(y.mean()), 4), "n": int(len(j))}
    report["performance"] = perf

    reasons = []
    if report["drift_detected"]:
        reasons.append(f"data drift on {report['drifted_features']} (share {report['drift_share']:.0%} >= {cfg['drift_share_retrain']:.0%})")
    if perf and perf["roc_auc"] < cfg["min_live_roc_auc"]:
        reasons.append(f"live ROC-AUC {perf['roc_auc']:.3f} < {cfg['min_live_roc_auc']}")
    report["retrain_reasons"] = reasons
    report["retrain_recommended"] = int(bool(reasons))
    report["status"] = "retraining recommended" if reasons else "healthy"
    _evidently(env, ref[features], cur[features], report)
    _write(env, report)
    return report


def _evidently(env: str, ref: pd.DataFrame, cur: pd.DataFrame, report: dict) -> None:
    try:
        from evidently import Report
        from evidently.presets import DataDriftPreset

        out = REPORTS_DIR / "monitoring" / f"evidently_{env}.html"
        out.parent.mkdir(parents=True, exist_ok=True)
        Report([DataDriftPreset()]).run(reference_data=ref, current_data=cur).save_html(str(out))
        report["evidently_html"] = str(out.relative_to(REPORTS_DIR.parent))
    except Exception as exc:  # noqa: BLE001  (optional dependency)
        report["evidently_html"] = f"not generated ({type(exc).__name__}); pip install evidently"


def _write(env: str, r: dict) -> None:
    d = REPORTS_DIR / "monitoring"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"latest_{env}.json").write_text(json.dumps(r, indent=2, default=str))
    with (d / f"history_{env}.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({k: r.get(k) for k in ("generated_at", "n_predictions", "drift_share", "drift_detected", "prediction_psi",
                                                   "predicted_churn_rate", "performance", "retrain_recommended")}, default=str) + "\n")
    (d / f"monitoring_report_{env}.md").write_text(markdown(r), encoding="utf-8")


def markdown(r: dict) -> str:
    lines = [f"# Monitoring report ({r['env']})", "", f"Generated {r['generated_at']} on {r.get('n_predictions', 0)} logged predictions "
             f"(reference: {r.get('n_reference')} rows, {r['thresholds'].get('reference', 'test')} set).", "", f"**Status: {r.get('status')}**", ""]
    if r.get("retrain_reasons"):
        lines += ["Reasons:", *[f"- {x}" for x in r["retrain_reasons"]], ""]
    if r.get("feature_drift"):
        lines += ["## Data drift", "", "| Feature | PSI | KS p-value | Reference mean | Current mean | Drift |", "|---|---|---|---|---|---|"]
        lines += [f"| {x['feature']} | {x['psi']} | {x['ks_pvalue']} | {x['reference_mean']} | {x['current_mean']} | {'yes' if x['drift'] else ''} |"
                  for x in r["feature_drift"]]
        lines += ["", f"Drift share: {r.get('drift_share')} (threshold {r['thresholds']['drift_share_retrain']}). "
                      f"Prediction PSI: {r.get('prediction_psi')}. Predicted churn rate {r.get('predicted_churn_rate')} "
                      f"vs {r.get('reference_churn_rate')} in the reference.", ""]
    perf = r.get("performance")
    lines += ["## Live performance", ""]
    if perf:
        lines += ["| Metric | Value |", "|---|---|", *[f"| {k} | {v} |" for k, v in perf.items()], ""]
    else:
        lines += [f"Not enough labelled predictions yet ({r.get('n_labelled', 0)}, minimum {r['thresholds']['min_labels_for_performance']}).", ""]
    lines += [f"Evidently report: {r.get('evidently_html')}", ""]
    return "\n".join(lines)


def main() -> None:
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--env", default="prod")
    p.add_argument("--last", type=int, default=2000)
    a = p.parse_args()
    r = run(a.env, a.last)
    print(json.dumps({k: r.get(k) for k in ("env", "status", "n_predictions", "drift_share", "drifted_features", "prediction_psi", "performance",
                                            "retrain_reasons")}, indent=2, default=str))


if __name__ == "__main__":
    main()
