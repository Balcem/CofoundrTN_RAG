"""Churn scoring tool: applies the champion model to active NexaFlow customers
and explains each prediction (SHAP for XGBoost, coefficients for the baseline)."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd

from cofoundr.config import get_settings
from cofoundr.ml.features import FEATURES, describe_factor, nexaflow_scoring_set

PLAN_NAMES = {1: "Starter", 2: "Growth", 3: "Enterprise"}


@dataclass
class _ModelCache:
    model: object = None
    meta: dict | None = None
    mtime: float = 0.0
    scores: pd.DataFrame | None = None
    scored_at: float = 0.0


_cache = _ModelCache()


def load_champion():
    s = get_settings()
    path = s.models_dir / "churn" / "champion.joblib"
    meta_path = s.models_dir / "churn" / "champion.json"
    if not path.exists():
        raise RuntimeError("No churn model found. Train one with: python -m cofoundr.ml.train_churn")
    mtime = path.stat().st_mtime
    if _cache.model is None or mtime != _cache.mtime:
        _cache.model, _cache.meta, _cache.mtime, _cache.scores = joblib.load(path), json.loads(meta_path.read_text()), mtime, None
    return _cache.model, _cache.meta


def _contributions(model, X: pd.DataFrame) -> np.ndarray:
    try:
        import shap
        from xgboost import XGBClassifier

        if isinstance(model, XGBClassifier):
            return np.asarray(shap.TreeExplainer(model).shap_values(X))
    except Exception:  # noqa: BLE001
        pass
    # linear baseline: coefficient x standardized value
    scaler, lr = model.steps[0][1], model.steps[-1][1]
    return scaler.transform(X) * lr.coef_[0]


def score_customers() -> pd.DataFrame:
    model, meta = load_champion()
    if _cache.scores is not None and time.time() - _cache.scored_at < 300:
        return _cache.scores
    df = nexaflow_scoring_set()
    X = df[FEATURES]
    df["churn_probability"] = model.predict_proba(X)[:, 1]
    # an explicit cancellation request is a known fact, not a prediction
    df.loc[df.cancellation_requested == 1, "churn_probability"] = np.maximum(df.loc[df.cancellation_requested == 1, "churn_probability"], 0.95)
    contrib = _contributions(model, X)
    factors = []
    for i in range(len(df)):
        order = np.argsort(-contrib[i])
        top = [FEATURES[j] for j in order if contrib[i][j] > 0][:3]
        factors.append([{"feature": f, "value": round(float(X.iloc[i][f]), 3), "contribution": round(float(contrib[i][FEATURES.index(f)]), 4),
                         "explanation": describe_factor(f, float(X.iloc[i][f]), float(contrib[i][FEATURES.index(f)]))} for f in top])
    df["factors"] = factors
    thr = meta["threshold"]
    df["risk_level"] = np.select([df.churn_probability >= max(thr, 0.5) + 0.15, df.churn_probability >= thr], ["high", "medium"], "low")
    df["plan"] = df.plan_id.map(PLAN_NAMES)
    _cache.scores, _cache.scored_at = df.sort_values("churn_probability", ascending=False), time.time()
    return _cache.scores


def predict_customer_churn(top_n: int = 10, customer_id: int | None = None, min_probability: float = 0.0,
                           expiring_within_days: int | None = None) -> dict:
    """Churn probabilities and main contributing factors for active customers."""
    if not 1 <= int(top_n) <= 200:
        raise ValueError("top_n must be between 1 and 200")
    df = score_customers()
    _, meta = load_champion()
    if customer_id is not None:
        df = df[df.customer_id == int(customer_id)]
        if df.empty:
            raise ValueError(f"Customer {customer_id} not found among active customers")
    if expiring_within_days is not None:
        df = df[df.days_to_expiry <= int(expiring_within_days)]
    df = df[df.churn_probability >= float(min_probability)]
    all_scores = score_customers()
    cols = ["customer_id", "name", "industry", "city", "plan", "billing_cycle", "monthly_price", "expiry_date", "days_to_expiry",
            "auto_renew", "cancellation_requested", "churn_probability", "risk_level", "factors"]
    rows = df.head(int(top_n))[cols].to_dict(orient="records")
    for r in rows:
        r["churn_probability"] = round(float(r["churn_probability"]), 3)
        r["monthly_price"] = round(float(r["monthly_price"]), 2)
    return {
        "model": {"source": meta["source"], "roc_auc": meta["metrics"]["roc_auc"], "threshold": meta["threshold"],
                  "registry_version": meta.get("model_version")},
        "population": {"active_customers": int(len(all_scores)), "high_risk": int((all_scores.risk_level == "high").sum()),
                       "medium_risk": int((all_scores.risk_level == "medium").sum()),
                       "mrr_at_risk": round(float(all_scores[all_scores.risk_level != "low"].monthly_price.sum()), 2)},
        "customers": rows,
        "note": "Probability of not renewing within 30 days of the next expiry date. Explicit cancellation requests are forced to >= 0.95.",
    }
